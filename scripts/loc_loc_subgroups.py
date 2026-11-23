"""Split the two-root `LOC + LOC` spans into subgroups by their external arcs.

A `LOC + LOC` span has two words, each attached to a word outside the span. The
labelled examples of this pattern are half ok, half wrong. This script takes every
such span in full_nochat, adds features of both roots (case, POS, lemma, deprel,
head) and two corpus features, and assigns each span one rule-based subgroup:

- A1_name_cut: the span is part of a longer name. The first word is `flat` to the
  word just before it and that word + span (or + first word) is a multi-word NE
  elsewhere in the corpus (`Salt [[Lake City]]`), or the second word is `flat` to
  the next word (`[[Rocca al]] Mare`).
- A2_flat_to_neighbour: first word `flat` to the capitalised word before it, but
  that combination is not a known NE (`Järvamaa [[Roovere küla]]`).
- B*: the first word is in a local or other non-modifier case (`Tallinnas`,
  `Eestist`), which a word inside a place name cannot be:
  B1 the second word is a capitalised word in such a case too (`Eestist Venemaale`),
  B2 the second word is capitalised and begins the next name (`Tallinnas Balti jaamas`),
  B3 the second word is lowercase (`Pirital mere ääres`, `Inglismaale külla`).
- C*: the second word is a generic place noun (GEO: `vald`, `küla`, `Vabariik`):
  C1 the first word is `conj` to an outside word (`Haanja ja [[Rõuge valla]]`),
  C2 any other attachment (`Saarepeedi valla [[Karula küla]]`).
- D*: the second word is capitalised and not generic:
  D0 the same text is one tree in most of its occurrences, at least 20
  (`Saudi Araabia`), D1 the second word modifies the next, lowercase, noun
  (`[[USA Carnegie]] sihtasutuse`), D2 the rest.
- E_other: everything else.

GEO is, with `--geo lists` (default), the union of the place-term lists in data/place_terms/
(geo-terms.txt, geo-terms-extra.txt, admin-terms.txt, street-terms.txt; see
`ne_syntax_consistency.place_terms` and notebooks/08_place_terms), or with
`--geo hand` the hand-made GENERIC_HAND set the 16 Nov subgroups were built with.

Outputs (--out, default results/pattern_subgroups/):
- loc_loc_spans.parquet: one row per span, features + `group`
- loc_loc_subgroups.csv: size and most frequent texts per subgroup
- examples_loc_loc_subgroups.csv: --n examples per subgroup in random order, for
  notebook 05 (no subgroup column, so labelling stays blind); the subgroup of
  each row is in examples_loc_loc_subgroups_key.csv. Refuses to overwrite;
  `--no-sample` skips it.

    uv run python scripts/loc_loc_subgroups.py            # ~5 min
    uv run python scripts/loc_loc_subgroups.py --no-sample --out results/pattern_subgroups_lists

Writing the spans with `--no-sample` into the default directory replaces the
spans and sizes that notebook 07 weights the 17 Nov labels with; use --out.
"""

import argparse
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from ne_syntax_consistency.gspan import _case
from ne_syntax_consistency.place_terms import geo_terms

ROOT = Path(__file__).resolve().parents[1]
SPANS = ROOT / "results/span_trees/span_trees_type_full_nochat_spans.parquet"
LABELLED = [
    ROOT / "results/span_trees/examples_type_full_nochat.csv",
    ROOT / "results/span_trees/examples_multiroot_type_full_nochatcopy.csv",
]
OUT = ROOT / "results/pattern_subgroups"
PATTERN = "LOC + LOC"
COLS = [
    "text_id",
    "words",
    "pos",
    "form",
    "lemma",
    "head",
    "deprel",
    "ne_tag",
    "ne_words",
]

# cases a word inside a place name cannot have before the head (Vabamorf `form`);
# p (partitive) and adt (short illative) are left out: often misanalysed genitives
LOCAL_CASES = {"in", "el", "ill", "ad", "abl", "all", "ter", "es", "ab", "kom", "tr"}
# generic heads of place names, lemma lowercased; from the lowercase second words
# of this pattern with frequency >= 5, plus capitalised state words (16 Nov);
# replaced by the place-term lists (--geo lists)
GENERIC_HAND = {
    "vald",
    "küla",
    "linn",
    "maakond",
    "riik",
    "saar",
    "osariik",
    "linnaosa",
    "järv",
    "meri",
    "jõgi",
    "laht",
    "oblast",
    "ookean",
    "poolsaar",
    "vabariik",
    "maantee",
    "asula",
    "mnt",
    "alevik",
    "alev",
    "liit",
    "looduskaitseala",
    "kanal",
    "kihelkond",
    "tn",
    "tänav",
    "liitriik",
    "kuningriik",
    "ühendriik",
    "regioon",
    "föderaalringkond",
    "rahvuspark",
    "väin",
    "impeerium",
    "liidumaa",
    "looduspark",
    "piirkond",
    "ühendkuningriik",
    "liitvabariik",
    "ühendemiraat",
    "ühend-emiraat",
    "rahvavabariik",
    "krai",
    "rajoon",
    "provints",
    "maakaitseala",
    "mägi",
    "org",
    "nsv",
    "föderatsioon",
    "suurhertsogiriik",
    "vürstiriik",
    "city",
}
KNOWN_MIN = 3  # a multi-word NE text counts as known from this many spans
ONE_TREE_MIN_N = 20


def root_features(s: dict, heads: list, ne_of: dict, i: int, name: str) -> dict:
    h = heads[i]
    has = h is not None
    return {
        name: s["words"][i],
        f"{name}_lemma": s["lemma"][i],
        f"{name}_pos": s["pos"][i],
        f"{name}_case": _case(s["form"][i]) or "-",
        f"{name}_deprel": s["deprel"][i],
        f"{name}_head": h if has else -1,
        f"{name}_head_word": s["words"][h] if has else "ROOT",
        f"{name}_head_lemma": s["lemma"][h] if has else "ROOT",
        f"{name}_head_pos": s["pos"][h] if has else "-",
        f"{name}_head_case": (_case(s["form"][h]) or "-") if has else "-",
        f"{name}_head_ne": ne_of.get(h, "") if has else "",
        f"{name}_head_dist": (h - i) if has else 0,
    }


def span_rows(s: dict, ne_indices: list[int]) -> list[dict]:
    w = s["words"]
    heads = [h - 1 if h else None for h in s["head"]]
    ne_of = {i: t for t, idx in zip(s["ne_tag"], s["ne_words"]) for i in idx}
    rows = []
    for k in ne_indices:
        a, b = sorted(s["ne_words"][k])
        marked = list(w)
        marked[a] = "[[" + marked[a]
        marked[b] = marked[b] + "]]"
        rows.append(
            {
                "text_id": s["text_id"],
                "ne_index": k,
                "ne_text": f"{w[a]} {w[b]}",
                **root_features(s, heads, ne_of, a, "w1"),
                **root_features(s, heads, ne_of, b, "w2"),
                "prev_word": w[a - 1] if a > 0 else "",
                "next_word": w[b + 1] if b + 1 < len(w) else "",
                "next_lemma": s["lemma"][b + 1] if b + 1 < len(w) else "",
                "next_pos": s["pos"][b + 1] if b + 1 < len(w) else "",
                # words outside the span that depend on a span word
                "out_children": "; ".join(
                    f"{w[c]}-{s['deprel'][c]}->{w[heads[c]]}"
                    for c in range(len(w))
                    if heads[c] in (a, b) and c not in (a, b)
                ),
                "root_heads": "; ".join(
                    f"{w[i]} -{s['deprel'][i]}-> "
                    + (w[heads[i]] if heads[i] is not None else "ROOT")
                    for i in (a, b)
                ),
                "other_nes": "; ".join(
                    " ".join(w[i] for i in sorted(idx)) + "=" + t
                    for j, (t, idx) in enumerate(zip(s["ne_tag"], s["ne_words"]))
                    if j != k
                ),
                "sentence": " ".join(marked),
            }
        )
    return rows


def extract(spans: pd.DataFrame) -> pd.DataFrame:
    want = spans.groupby("text_id")["ne_index"].apply(list).to_dict()
    ids = sorted(want)
    rows = []
    for f in sorted((ROOT / "data/full").glob("part_*.parquet")):
        lo, hi = (int(x) for x in f.stem.split("_")[1:])
        sel = [t for t in ids if lo <= t < hi]
        if not sel:
            continue
        table = pq.read_table(f, columns=COLS, filters=[("text_id", "in", sel)])
        for s in table.to_pylist():
            rows.extend(span_rows(s, want[s["text_id"]]))
    return pd.DataFrame(rows)


def corpus_features(d: pd.DataFrame) -> pd.DataFrame:
    """Known multi-word NE texts left of the span; one-tree share of each text."""
    multi = pq.read_table(
        SPANS, columns=["ne_text", "nertag", "n_roots"], filters=[("n_words", ">=", 2)]
    ).to_pandas()
    lex = multi["ne_text"].value_counts()
    d["known_left3"] = (d.w1_head_word + " " + d.ne_text).map(lex).fillna(0).astype(int)
    d["known_left2"] = (d.w1_head_word + " " + d.w1).map(lex).fillna(0).astype(int)
    same = multi[multi["ne_text"].isin(set(d["ne_text"]))]
    stats = same.groupby("ne_text").agg(
        text_n=("n_roots", "size"),
        text_one_tree=("n_roots", lambda x: (x == 1).mean()),
        text_loc_share=("nertag", lambda x: (x == "LOC").mean()),
    )
    return d.join(stats, on="ne_text")


def group(r, geo: set[str]) -> str:
    if (
        r.w1_deprel.startswith("flat")
        and r.w1_head_dist == -1
        and r.w1_head_word[:1].isupper()
    ):
        known = max(r.known_left3, r.known_left2) >= KNOWN_MIN
        return "A1_name_cut" if known else "A2_flat_to_neighbour"
    if r.w2_deprel.startswith("flat") and r.w2_head_dist == 1:
        return "A1_name_cut"
    if r.w1_case in LOCAL_CASES:
        if not r.w2[:1].isupper():
            return "B3_common_word"
        return "B1_two_places" if r.w2_case in LOCAL_CASES else "B2_next_name_start"
    if r.w2_lemma.lower() in geo:
        return "C1_generic_coord" if r.w1_deprel == "conj" else "C2_generic_other"
    if r.w2[:1].isupper():
        if r.text_n >= ONE_TREE_MIN_N and r.text_one_tree > 0.5:
            return "D0_usually_one_tree"
        if (
            r.w2_head_dist > 0
            and r.w2_head_pos in ("S", "H", "Y")
            and r.w2_head_word[:1].islower()
        ):
            return "D1_w2_modifies_next"
        return "D2_two_proper"
    return "E_other"


def summary(d: pd.DataFrame) -> pd.DataFrame:
    g = d.groupby("group")
    out = pd.DataFrame(
        {
            "n_spans": g.size(),
            "share": g.size() / len(d),
            "n_texts": g["ne_text"].nunique(),
            "top_texts": g["ne_text"].agg(
                lambda x: "; ".join(
                    f"{t} ({n})" for t, n in x.value_counts().head(8).items()
                )
            ),
        }
    )
    return out.reset_index()


def labelling_sample(d: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """n spans per subgroup with distinct texts, without the already labelled ones."""
    done = pd.concat(pd.read_csv(p, usecols=["text_id", "ne_index"]) for p in LABELLED)
    done = set(zip(done.text_id, done.ne_index))
    pool = d[[(t, k) not in done for t, k in zip(d.text_id, d.ne_index)]]
    pool = pool.sample(frac=1, random_state=seed).drop_duplicates("ne_text")
    counts = d["ne_text"].value_counts()
    picked = pool.groupby("group", group_keys=False).head(n)
    picked = picked.sample(frac=1, random_state=seed).reset_index(drop=True)
    return picked.assign(
        nertag="LOC",
        rank=1,
        pattern=PATTERN,
        support=len(d),
        ne_text_count=picked["ne_text"].map(counts),
        ne="",
        ne_fix="",
        note="",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--n", type=int, default=10, help="examples per subgroup")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--geo", choices=["lists", "hand"], default="lists")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument(
        "--no-sample", action="store_true", help="skip the labelling sample"
    )
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    sample_path = out / "examples_loc_loc_subgroups.csv"
    if not args.no_sample and sample_path.exists():
        raise SystemExit(f"{sample_path} exists (may hold labels); move it first")
    geo = set(geo_terms()) if args.geo == "lists" else GENERIC_HAND

    spans = pd.read_parquet(SPANS, filters=[("pattern", "==", PATTERN)])
    d = corpus_features(extract(spans))
    d["group"] = d.apply(group, axis=1, geo=geo)
    d.to_parquet(out / "loc_loc_spans.parquet", index=False)
    table = summary(d)
    table.to_csv(out / "loc_loc_subgroups.csv", index=False)
    print(table[["group", "n_spans", "share", "n_texts"]].to_string(index=False))
    if args.no_sample:
        print(f"wrote {len(d)} spans to {out}")
        return

    sample = labelling_sample(d, args.n, args.seed)
    sample[["text_id", "ne_index", "ne_text", "group"]].to_csv(
        out / "examples_loc_loc_subgroups_key.csv", index=False
    )
    columns = [
        "nertag",
        "rank",
        "pattern",
        "support",
        "text_id",
        "ne_index",
        "ne_text",
        "ne_text_count",
        "root_heads",
        "other_nes",
        "sentence",
        "ne",
        "ne_fix",
        "note",
    ]
    sample[columns].to_csv(sample_path, index=False)
    print(f"wrote {len(d)} spans and {len(sample)} examples to {out}")


if __name__ == "__main__":
    main()
