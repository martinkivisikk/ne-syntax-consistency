"""Match the final rules on full dependency trees, with the NE labels relaxed.

    uv run python scripts/rule_matches.py data/sample_200000_s1.parquet

Each rule in `_rules.csv` is matched on POS, case and deprel only, then every
match is classified by the NE annotation the matched words actually have:

- holds:   the focal words form one span of the rule's type
- retype:  the focal words form one span of another type (the rule's exceptions)
- extend:  some focal words are in a span, the others are outside every NE
- merge:   the focal words are spread over two or more spans
- missing: no focal word is in an NE
- shrink:  the focal span also covers a word the rule expects outside every NE

Non-focal typed words (e.g. `PER:H:n`) must be in another NE of that type, and
`O` words outside every NE (except for `shrink`); other matches are dropped.
Full trees have no dependents cap, so `holds` and `retype` can exceed the gSpan
supports slightly. Writes results/gspan/rule_matches_<sample>.csv (one row per match)
and prints the counts per rule.
"""

import argparse
import ast
import collections
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from ne_syntax_consistency.gspan import FOCUS, _case

RESULTS = Path(__file__).resolve().parents[1] / "results" / "gspan"
_DFS_EDGE = re.compile(r"\(frm=(\d+), to=(\d+), vevlb=(\(.*?\))\)")


def rule_tree(dfs_code: str) -> dict:
    """Word nodes {id: (focal, ne_type, "POS:case")} and arcs [(head, dep, deprel)]."""
    labels, ends = {}, collections.defaultdict(dict)
    for frm, to, vevlb in _DFS_EDGE.findall(dfs_code):
        vlb1, elb, vlb2 = ast.literal_eval(vevlb)
        for v, label in ((int(frm), vlb1), (int(to), vlb2)):
            if label != -1:
                labels[v] = label
        ends[(int(frm), int(to))] = elb
    words, rels = {}, {}
    for v, label in labels.items():
        if label.startswith("dep:"):
            rels[v] = label[4:]
        else:
            focal = label.startswith(FOCUS)
            ne, pos, case = label.removeprefix(FOCUS).split(":")
            words[v] = (focal, ne, f"{pos}:{case}")
    arc_ends = collections.defaultdict(dict)
    for (a, b), elb in ends.items():
        rel, word = (a, b) if a in rels else (b, a)
        arc_ends[rel][elb] = word
    arcs = [(e["h"], e["d"], rels[r]) for r, e in arc_ends.items()]
    deps = {d for _, d, _ in arcs}
    (root,) = set(words) - deps
    order, children = [root], collections.defaultdict(list)
    for h, d, rel in arcs:
        children[h].append((d, rel))
    for v in order:  # BFS order: every node after its head
        order.extend(d for d, _ in children[v])
    head_of = {d: (h, rel) for h, d, rel in arcs}
    return {"words": words, "order": order, "head_of": head_of}


def embeddings(tree: dict, labels: list[str], heads: list, deprels: list) -> list:
    """All injective maps pattern word -> token index (POS:case and arcs match)."""
    words, order, head_of = tree["words"], tree["order"], tree["head_of"]
    children = collections.defaultdict(list)
    for i, h in enumerate(heads):
        if h is not None:
            children[h, deprels[i]].append(i)
    out = []

    def extend(k: int, m: dict) -> None:
        if k == len(order):
            out.append(dict(m))
            return
        v = order[k]
        h, rel = head_of[v]
        for t in children[m[h], rel]:
            if labels[t] == words[v][2] and t not in m.values():
                m[v] = t
                extend(k + 1, m)
                del m[v]

    root = order[0]
    for t, label in enumerate(labels):
        if label == words[root][2]:
            extend(1, {root: t})
    return out


def classify(tree: dict, m: dict, span_of: list, type_of: dict, rule_type: str):
    words = tree["words"]
    focal = [m[v] for v, w in words.items() if w[0]]
    spans = {span_of[t] for t in focal}
    in_span = spans - {None}
    shrink = False
    for v, (is_focal, ne, _) in words.items():
        if is_focal:
            continue
        s = span_of[m[v]]
        if ne == "O":
            if s is None:
                continue
            if len(spans) == 1 and s in spans:
                shrink = True
                continue
            return None
        if s is None or s in spans or type_of[s] != ne:
            return None
    if shrink:
        return "shrink"
    if spans == {None}:
        return "missing"
    if None in spans:
        return "extend"
    if len(in_span) > 1:
        return "merge"
    return "holds" if type_of[next(iter(in_span))] == rule_type else "retype"


def mark(words: list[str], ne_tag: list, ne_words: list, matched: set) -> str:
    """Sentence with NE spans as [..]TYPE and matched words as **word**."""
    starts = {min(idx): (max(idx), tag) for tag, idx in zip(ne_tag, ne_words)}
    out, end = [], {}
    for i, w in enumerate(words):
        if i in starts:
            out.append("[")
            end[starts[i][0]] = starts[i][1]
        out.append(f"**{w}**" if i in matched else w)
        if i in end:
            out.append(f"]{end.pop(i)}")
    return " ".join(out).replace("[ ", "[").replace(" ]", "]")


def match_batch(args) -> list[dict]:
    sentences, rules = args
    rows = []
    for s in sentences:
        n = len(s["words"])
        labels = [f"{p}:{_case(f) or '-'}" for p, f in zip(s["pos"], s["form"])]
        heads = [h - 1 if h else None for h in s["head"]]
        span_of, type_of = [None] * n, {}
        for k, (tag, idx) in enumerate(zip(s["ne_tag"], s["ne_words"])):
            type_of[k] = tag
            for i in idx:
                span_of[i] = k
        for rule_id, rule_type, tree in rules:
            seen = set()
            for m in embeddings(tree, labels, heads, s["deprel"]):
                cat = classify(tree, m, span_of, type_of, rule_type)
                focal = tuple(sorted(m[v] for v, w in tree["words"].items() if w[0]))
                if cat is None or focal in seen:
                    continue
                seen.add(focal)
                spans = {span_of[t] for t in focal} - {None}
                rows.append(
                    {
                        "rule": rule_id,
                        "category": cat,
                        "text_id": s["text_id"],
                        "focal_words": " ".join(s["words"][t] for t in focal),
                        "nertag": ",".join(sorted(type_of[k] for k in spans)),
                        "n_words": n,
                        "sentence": mark(
                            s["words"], s["ne_tag"], s["ne_words"], set(m.values())
                        ),
                    }
                )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("sample", type=Path)
    parser.add_argument("--level", default="pos_case")
    args = parser.parse_args()

    stem = RESULTS / f"gspan_{args.level}_{args.sample.stem}_pertype"
    rules = pd.read_csv(f"{stem}_rules.csv")
    trees = [(k + 1, r.group, rule_tree(r.dfs_code)) for k, r in rules.iterrows()]
    cols = ["text_id", "words", "pos", "form", "head", "deprel", "ne_tag", "ne_words"]
    batches = [
        (b.to_pylist(), trees)
        for b in pq.ParquetFile(args.sample).iter_batches(10_000, columns=cols)
    ]
    with ProcessPoolExecutor() as pool:
        rows = [r for rs in pool.map(match_batch, batches) for r in rs]
    out = pd.DataFrame(rows)
    path = RESULTS / f"rule_matches_{args.sample.stem}.csv"
    out.to_csv(path, index=False)
    counts = out.pivot_table(
        index="rule", columns="category", values="text_id", aggfunc="size"
    )
    print(counts.fillna(0).astype(int).to_string())
    print(f"wrote {path} ({len(out)} matches)")


if __name__ == "__main__":
    main()
