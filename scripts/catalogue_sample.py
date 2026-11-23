"""Draw more LOC + LOC examples to label for some catalogue entries.

    uv run python scripts/catalogue_sample.py B1b B2b --n 20 --name b1b_b2b

Takes the spans of the given entries (`ne_syntax_consistency.catalogue_loc_loc`)
from --spans (default results/loc_loc/subgroups_lists/loc_loc_spans.parquet, the
same span table scripts/export_catalogue.py uses, so a span drawn for an entry is
counted in that entry on the catalogue page), leaves out spans that are already
labelled (any examples_*.csv in results/loc_loc/subgroups/ and the span-tree
example files), and writes --n spans per entry with distinct texts, in random order and
without the entry column, for notebook 04:

- results/loc_loc/subgroups/examples_loc_loc_<name>.csv (refuses to overwrite)
- results/loc_loc/subgroups/examples_loc_loc_<name>_key.csv: the entry of each row
"""

import argparse
from pathlib import Path

import pandas as pd

from ne_syntax_consistency.catalogue_loc_loc import ENTRIES, PATTERN

ROOT = Path(__file__).resolve().parents[1]
# labelled examples: their spans are skipped, new samples are written here
SUB = ROOT / "results/loc_loc/subgroups"
# spans grouped with the place-term lists, as in scripts/export_catalogue.py
SPANS = ROOT / "results/loc_loc/subgroups_lists/loc_loc_spans.parquet"
LABELLED = [
    ROOT / "results/span_trees/examples_type_full_nochat.csv",
    ROOT / "results/span_trees/examples_multiroot_type_full_nochat.csv",
]
COLUMNS = [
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


def labelled_files() -> list[Path]:
    own = [p for p in SUB.glob("examples_*.csv") if not p.stem.endswith("_key")]
    return own + LABELLED


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("entries", nargs="+", help="entry ids, e.g. B1b B2b")
    parser.add_argument("--n", type=int, default=20, help="spans per entry")
    parser.add_argument("--name", required=True, help="output file suffix")
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--spans", type=Path, default=SPANS)
    args = parser.parse_args()

    out = SUB / f"examples_loc_loc_{args.name}.csv"
    if out.exists():
        raise SystemExit(f"{out} exists (may hold labels); move it first")
    by_id = {e.id: e for e in ENTRIES}
    if unknown := [i for i in args.entries if i not in by_id]:
        raise SystemExit(f"unknown entries {unknown}; known: {list(by_id)}")

    d = pd.read_parquet(args.spans)
    done = pd.concat(
        pd.read_csv(p, usecols=["text_id", "ne_index"]) for p in labelled_files()
    )
    done_keys = set(zip(done.text_id, done.ne_index))
    counts = d["ne_text"].value_counts()

    picked = []
    for i in args.entries:
        pool = d[by_id[i].select(d)]
        pool = pool[[k not in done_keys for k in zip(pool.text_id, pool.ne_index)]]
        pool = pool.sample(frac=1, random_state=args.seed).drop_duplicates("ne_text")
        if len(pool) < args.n:
            print(f"{i}: only {len(pool)} unlabelled distinct texts")
        picked.append(pool.head(args.n).assign(entry=i))
    sample = pd.concat(picked).sample(frac=1, random_state=args.seed)
    sample = sample.reset_index(drop=True).assign(
        nertag="LOC",
        rank=1,
        pattern=PATTERN,
        support=len(d),
        ne_text_count=lambda x: x["ne_text"].map(counts),
        ne="",
        ne_fix="",
        note="",
    )
    sample[["text_id", "ne_index", "ne_text", "entry"]].to_csv(
        SUB / f"examples_loc_loc_{args.name}_key.csv", index=False
    )
    sample[COLUMNS].to_csv(out, index=False)
    print(sample["entry"].value_counts().to_string())
    print(f"wrote {len(sample)} examples to {out}")


if __name__ == "__main__":
    main()
