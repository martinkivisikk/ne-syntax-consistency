"""Catalogue of title and role nouns next to NEs (`professor Kala`).

    uv run python scripts/appos_titles.py
    uv run python scripts/appos_titles.py --files 5   # quick run on 5 files

Collects the candidates of `ne_syntax_consistency.titles` from every file in
--data (default data/full, text_id < --max-id, i.e. without the chat section)
(common nouns and abbreviations, POS S/Y; proper nouns are not candidates) and
writes to --out (default results/appos_titles/):

- candidates.parquet: one row per (NE, title word), all NE types
- title_lemmas_PER.csv: per lemma (PER spans) counts, share inside the span,
  arc shares, other arcs, frequent modifiers, examples, and the catalogue
  columns `category` (titles.CATEGORIES, empty if dropped), `drop` (reason)
  and `wn_lemma` (the WordNet lemma used)
- titles.csv: the catalogue, the rows of title_lemmas_PER.csv with a category
- --terms (default data/title_terms/): the catalogue as term lists, one file
  per category (role, kinship, honorific, group), one lemma per line
- title_lemmas_all.csv: per lemma counts over all NE types, no filtering
- gold_check.csv: the same arcs on the gold UD EDT/EWT files (all splits) for
  the catalogue lemmas, by treebank, split, NE type, inside and arc; UD NE
  tags (GEP, PROD, ...) are kept as they are

The catalogue is built by rules (titles.catalogue), with no hand decisions, so
every output is regenerated and can be overwritten. The first run downloads
EstNLTK's Estonian WordNet (~26 MB) into the EstNLTK resources folder.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from estnltk.wordnet import Wordnet

from ne_syntax_consistency.titles import (
    catalogue,
    lemma_table,
    title_candidates,
    wordnet_senses,
    write_term_lists,
)

ROOT = Path(__file__).resolve().parents[1]
COLUMNS = ["text_id", "words", "pos", "lemma", "head", "deprel", "ne_tag", "ne_words"]


def file_candidates(path: Path, max_id: int | None) -> pd.DataFrame:
    rows = []
    for sentence in pq.read_table(path, columns=COLUMNS).to_pylist():
        if max_id is None or sentence["text_id"] < max_id:
            rows.extend(title_candidates(sentence))
    return pd.DataFrame(rows)


def gold_check(data: Path, titles: set[str]) -> pd.DataFrame:
    rows = []
    for tb in ("edt", "ewt"):
        for split in ("train", "dev", "test"):
            path = data / f"ud_{tb}_{split}.parquet"
            for sentence in pq.read_table(path, columns=COLUMNS).to_pylist():
                for r in title_candidates(sentence):
                    rows.append({"treebank": tb, "split": split, **r})
    g = pd.DataFrame(rows)
    g = g[g["title_lemma"].isin(titles)]
    keys = ["treebank", "split", "ne_tag", "inside", "arc_dir", "arc_deprel"]
    return (
        g.groupby(keys)
        .size()
        .rename("n")
        .reset_index()
        .sort_values(["treebank", "split", "n"], ascending=[True, True, False])
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, default=ROOT / "data/full")
    parser.add_argument("--max-id", type=int, default=19256634)
    parser.add_argument("--min-n", type=int, default=20)
    parser.add_argument("--files", type=int, help="only the first N files")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path, default=ROOT / "results/appos_titles")
    parser.add_argument("--terms", type=Path, default=ROOT / "data/title_terms")
    args = parser.parse_args()

    files = sorted(args.data.glob("*.parquet"))[: args.files]
    with ProcessPoolExecutor(args.workers) as pool:
        parts = list(pool.map(file_candidates, files, [args.max_id] * len(files)))
    cands = pd.concat([p for p in parts if len(p)], ignore_index=True)

    args.out.mkdir(parents=True, exist_ok=True)
    cands.to_parquet(args.out / "candidates.parquet", index=False)
    wn = Wordnet()
    senses = cache(lambda lemma: wordnet_senses(lemma, wn))
    per = catalogue(lemma_table(cands[cands["ne_tag"] == "PER"]), senses, args.min_n)
    per.to_csv(args.out / "title_lemmas_PER.csv", index=False)
    kept = per[per["category"] != ""]
    kept.to_csv(args.out / "titles.csv", index=False)
    if args.files is None:  # a partial run must not replace the full lists
        print("term lists:", write_term_lists(kept, args.terms))
    lemma_table(cands).to_csv(args.out / "title_lemmas_all.csv", index=False)
    gold = gold_check(ROOT / "data", set(kept["title_lemma"]))
    gold.to_csv(args.out / "gold_check.csv", index=False)

    n_per = (cands["ne_tag"] == "PER").sum()
    print(f"{len(files)} files, {len(cands)} candidates ({n_per} PER)")
    print(per["drop"].replace("", "kept").value_counts().to_string())
    print(kept["category"].value_counts().to_string())
    print(f"outputs in {args.out}")


if __name__ == "__main__":
    main()
