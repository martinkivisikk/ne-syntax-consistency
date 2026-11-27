"""Save every LOC + LOC span of each catalogue entry, not only the examples.

    uv run python scripts/export_catalogue_spans.py

Applies each entry's mask (`ne_syntax_consistency.catalogue_loc_loc`) to the
span table of scripts/loc_loc_subgroups.py (--spans, default the run with the
place-term lists, as in scripts/export_catalogue.py) and writes to --out
(default results/loc_loc/catalogue/spans/):

- <entry>.csv: the entry's spans, most frequent texts first, with the fix the
  entry proposes (`fix`, NE texts joined by " | "; empty for entries without
  an automatic NE fix), the sentence with the span in [[...]], the arcs and the
  label (`ne`, `ne_fix`, `annotator`) where the span is labelled
- all_spans.parquet: the same rows for all entries, with every span-table column
- index.csv: per entry its title, status, number of spans, distinct texts and
  labelled spans

included. The script checks that the entries cover every span exactly once.
Everything is regenerated from the span table and the labels, so the outputs
can be overwritten.
"""

import argparse
from pathlib import Path

import pandas as pd
from export_catalogue import SPANS, load_labels

from ne_syntax_consistency.catalogue import entry_spans
from ne_syntax_consistency.catalogue_loc_loc import ENTRIES

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/loc_loc/catalogue/spans"
KEY = ["text_id", "ne_index"]
CSV_COLUMNS = [
    "entry",
    "status",
    "text_id",
    "ne_index",
    "ne_text",
    "ne_text_count",
    "fix",
    "ne",
    "ne_fix",
    "annotator",
    "sentence",
    "root_heads",
    "out_children",
    "other_nes",
    "prev_word",
    "next_word",
    "w1_pos",
    "w1_case",
    "w1_deprel",
    "w2_pos",
    "w2_case",
    "w2_deprel",
    "group",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--spans", type=Path, default=SPANS)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    spans = pd.read_parquet(args.spans)
    spans["ne_text_count"] = spans["ne_text"].map(spans["ne_text"].value_counts())
    labels = load_labels()[KEY + ["ne", "ne_fix", "annotator"]]
    # a span labelled in two files keeps its first label (the page's order)
    labels = labels.drop_duplicates(KEY)

    tables = [entry_spans(e, spans) for e in ENTRIES]
    covered = pd.concat(t[KEY] for t in tables)
    if len(covered) != len(spans) or covered.duplicated().any():
        raise SystemExit(
            f"entries must cover every span exactly once: {len(covered)} rows "
            f"for {len(spans)} spans, {covered.duplicated().sum()} duplicates"
        )

    args.out.mkdir(parents=True, exist_ok=True)
    index, parts = [], []
    for e, t in zip(ENTRIES, tables, strict=True):
        t = t.merge(labels, on=KEY, how="left").fillna(
            {"ne": "", "ne_fix": "", "annotator": ""}
        )
        t = t.sort_values(
            ["ne_text_count", "ne_text", "text_id", "ne_index"],
            ascending=[False, True, True, True],
        )
        t[CSV_COLUMNS].to_csv(args.out / f"{e.id}.csv", index=False)
        parts.append(t)
        index.append(
            {
                "entry": e.id,
                "title": e.title,
                "status": e.status,
                "n_spans": len(t),
                "n_texts": t["ne_text"].nunique(),
                "n_labelled": int((t["ne"] != "").sum()),
                "file": f"{e.id}.csv",
            }
        )
    pd.concat(parts, ignore_index=True).to_parquet(args.out / "all_spans.parquet")
    index = pd.DataFrame(index)
    index.to_csv(args.out / "index.csv", index=False)
    print(index.to_string(index=False))
    print(f"wrote {index['n_spans'].sum():,} spans to {args.out}")


if __name__ == "__main__":
    main()
