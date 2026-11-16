"""Whole internal dependency trees of NE spans.

Each NE span gets exactly one pattern: the tree formed by its words and the
arcs between them. Counting these gives the support of complete patterns only
(no sub-patterns), unlike gSpan, which counts every connected subgraph.

Notation: a word is written as its label; each dependent is a bracket that
starts with its deprel, placed on the side of its head where it occurs in the
sentence. Spans with several roots (words whose head is outside the span) are
forests; their trees are joined with " + " in word order.

    Mart Laar                    PER [flat PER]
    Eesti Posti Tartu osakond    [nmod [nmod ORG] ORG] [nmod ORG] ORG
"""

import collections
from collections.abc import Iterator

import pandas as pd

from ne_syntax_consistency.gspan import _case

LABELS = ("type", "pos", "pos_case")


def _label(sentence: dict, i: int, tag: str, label: str) -> str:
    if label == "type":
        return tag
    pos = sentence["pos"][i]
    if label == "pos":
        return pos
    return f"{pos}:{_case(sentence['form'][i]) or '-'}"


def span_tree(sentence: dict, idx, tag: str, label: str = "type") -> dict:
    """The internal tree of one span (word indices `idx`) as a pattern string."""
    if label not in LABELS:
        raise ValueError(f"label must be one of {LABELS}")
    span = sorted(idx)
    in_span = set(span)
    # Stanza ids are 1-based; convert heads to 0-based indices, root -> None
    heads = [h - 1 if h else None for h in sentence["head"]]
    deprels = sentence["deprel"]
    children = collections.defaultdict(list)
    roots = []
    for i in span:
        if heads[i] in in_span:
            children[heads[i]].append(i)
        else:
            roots.append(i)

    def render(i: int) -> str:
        left = [f"[{deprels[c]} {render(c)}]" for c in children[i] if c < i]
        right = [f"[{deprels[c]} {render(c)}]" for c in children[i] if c > i]
        return " ".join([*left, _label(sentence, i, tag, label), *right])

    words = sentence["words"]
    return {
        "pattern": " + ".join(render(r) for r in roots),
        "n_words": len(span),
        "n_roots": len(roots),
        # relation of each root to the word outside the span
        "ext_deprel": "+".join(deprels[r] for r in roots),
        "ne_text": " ".join(words[i] for i in span),
    }


def span_trees(sentence: dict, label: str = "type") -> Iterator[dict]:
    """One row per NE span in a sentence record (see data.SENTENCE_SCHEMA)."""
    for ne_index, (tag, idx) in enumerate(
        zip(sentence["ne_tag"], sentence["ne_words"])
    ):
        yield {
            "text_id": sentence["text_id"],
            "ne_index": ne_index,
            "nertag": tag,
            **span_tree(sentence, idx, tag, label),
        }


def support_table(spans: pd.DataFrame) -> pd.DataFrame:
    """Support per NE type and pattern from span_trees rows, most frequent first."""
    table = (
        spans.groupby(["nertag", "pattern"])
        .agg(
            support=("pattern", "size"),
            n_words=("n_words", "first"),
            n_roots=("n_roots", "first"),
            example=("ne_text", "first"),
        )
        .reset_index()
    )
    return _with_shares(table)


def merge_support_tables(tables: list[pd.DataFrame]) -> pd.DataFrame:
    """Combine support_table results of consecutive chunks of spans.

    Gives the same table as support_table on all spans at once: supports are
    added up and n_words, n_roots and example come from the first chunk.
    """
    table = (
        pd.concat(tables)
        .groupby(["nertag", "pattern"], sort=False)
        .agg(
            support=("support", "sum"),
            n_words=("n_words", "first"),
            n_roots=("n_roots", "first"),
            example=("example", "first"),
        )
        .reset_index()
    )
    return _with_shares(table)


def _with_shares(table: pd.DataFrame) -> pd.DataFrame:
    table["share_of_type"] = table["support"] / table.groupby("nertag")[
        "support"
    ].transform("sum")
    # stable sort keeps ties in (nertag, pattern) order, as support_table does
    return table.sort_values(
        ["nertag", "support", "pattern"], ascending=[True, False, True]
    ).reset_index(drop=True)


def top_patterns(table: pd.DataFrame, min_support: int, top_n: int) -> pd.DataFrame:
    """The top_n most frequent patterns per NE type with support >= min_support."""
    top = (
        table[table["support"] >= min_support]
        .sort_values(["nertag", "support"], ascending=[True, False])
        .groupby("nertag", group_keys=False)
        .head(top_n)
    )
    return top.assign(rank=top.groupby("nertag").cumcount() + 1)


def sample_examples(
    spans: pd.DataFrame, top: pd.DataFrame, n: int, seed: int, distinct: bool = True
) -> pd.DataFrame:
    """Up to n random spans for each (nertag, pattern) in top.

    With distinct=True, each span text (ne_text) is drawn at most once per
    pattern, so one very frequent name (e.g. "/ EMÜ" from EU directive numbers)
    cannot fill a pattern's examples; spans are shuffled and the first span of
    each text is kept, so texts are drawn in proportion to their frequency but
    without replacement (frequent names appear once, next to rare ones).
    ne_text_count is the number of the pattern's spans with that text, to
    weight labels back to span level. With distinct=False, spans are drawn uniformly. The same
    arguments give the same examples (the export script and notebook 04 agree).
    """
    examples = []
    for p in top.itertuples():
        m = spans[(spans["nertag"] == p.nertag) & (spans["pattern"] == p.pattern)]
        counts = m["ne_text"].value_counts()
        if distinct:
            drawn = (
                m.sample(frac=1, random_state=seed).drop_duplicates("ne_text").head(n)
            )
        else:
            drawn = m.sample(n=min(n, len(m)), random_state=seed)
        examples.append(
            drawn.assign(
                rank=p.rank,
                support=p.support,
                share_of_type=p.share_of_type,
                ne_text_count=drawn["ne_text"].map(counts).to_numpy(),
            )
        )
    return pd.concat(examples, ignore_index=True)


ROOT_STRATA = ("2", "3", "4+")


def root_stratum(n_roots: int) -> str:
    """Stratum of a multi-root span by its number of roots: "2", "3" or "4+"."""
    if n_roots < 2:
        raise ValueError("single-root spans have no root stratum")
    return str(n_roots) if n_roots < 4 else "4+"


def sample_by_roots(
    spans: pd.DataFrame, n: int, seed: int, distinct: bool = True
) -> pd.DataFrame:
    """Up to n random multi-root spans per (nertag, root stratum).

    Strata are the span's NE type x number of roots (2, 3, 4+); single-root
    spans are left out. Within a stratum spans are drawn uniformly, so common
    shapes (e.g. `ORG + ORG`) get most examples. With distinct=True each span
    text is drawn at most once per stratum (as in sample_examples).
    stratum_size is the number of spans in the stratum, to weight labels back
    to span level (weight = stratum_size / examples drawn); ne_text_count is the
    number of the stratum's spans with that text; support is the pattern's
    number of spans of that type.
    """
    multi = spans[spans["n_roots"] >= 2].assign(
        stratum=lambda d: d["n_roots"].map(root_stratum)
    )
    support = multi.groupby(["nertag", "pattern"], observed=True).size()
    examples = []
    for (nertag, stratum), m in multi.groupby(["nertag", "stratum"], observed=True):
        counts = m["ne_text"].value_counts()
        shuffled = m.sample(frac=1, random_state=seed)
        drawn = (shuffled.drop_duplicates("ne_text") if distinct else shuffled).head(n)
        examples.append(
            drawn.assign(
                stratum_size=len(m),
                ne_text_count=drawn["ne_text"].map(counts).to_numpy(),
                support=[support[(nertag, p)] for p in drawn["pattern"]],
            )
        )
    order = {s: i for i, s in enumerate(ROOT_STRATA)}
    out = pd.concat(examples, ignore_index=True)
    return out.sort_values(
        ["nertag", "stratum"],
        key=lambda c: c.map(order) if c.name == "stratum" else c,
        kind="stable",
    ).reset_index(drop=True)
