"""Write the LOC + LOC pattern catalogue as one standalone HTML page.

    uv run python scripts/export_catalogue.py

Reads the entries in `ne_syntax_consistency.catalogue_loc_loc`, the spans of
scripts/loc_loc_subgroups.py (--spans, default the run with the place-term lists
in results/loc_loc/subgroups_lists/), the blind labels in results/loc_loc/subgroups/ and
the example sentences from data/full, and writes results/loc_loc/catalogue/loc_loc.html:
a summary table, then one card per entry with the condition, problem, fix,
generic before/after schemes, size, labelled error rate and real examples.
"""

import argparse
import html
from datetime import date
from pathlib import Path

import pandas as pd

from ne_syntax_consistency.catalogue import STATUS, entry_html, entry_stats
from ne_syntax_consistency.catalogue_loc_loc import ENTRIES, PATTERN
from ne_syntax_consistency.labelling import load_sentences
from ne_syntax_consistency.viz import record_svg

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / "results/loc_loc/subgroups"  # labels (examples_loc_loc_*.csv)
# spans grouped with the place-term lists (loc_loc_subgroups.py --out ...)
SPANS = ROOT / "results/loc_loc/subgroups_lists/loc_loc_spans.parquet"
OUT = ROOT / "results/loc_loc/catalogue/loc_loc.html"

CSS = """
:root { color-scheme: light; }
body { font-family: system-ui, -apple-system, 'Segoe UI', Arial, sans-serif;
  background: #fff; color: #222; max-width: 1200px; margin: 0 auto;
  padding: 16px; line-height: 1.45; }
h2 { border-bottom: 2px solid #ddd; padding-bottom: 4px; margin-top: 2.2em; }
code { background: #f2f2f2; padding: 0 3px; border-radius: 3px; }
table { border-collapse: collapse; margin: 8px 0; }
th, td { border: 1px solid #ddd; padding: 3px 8px; text-align: left;
  vertical-align: top; }
td.num { text-align: right; }
table.facts th { width: 6em; background: #fafafa; }
table.facts ul { margin: 0; padding-left: 1.2em; }
.status { font-size: 0.6em; color: #fff; padding: 2px 8px; border-radius: 3px;
  vertical-align: middle; }
.fix .status { background: #2b8a3e; }
.flag .status { background: #e67700; }
.exception .status { background: #6b6b6b; }
.layer { font-size: 0.85em; padding: 0 5px; border-radius: 3px; border: 1px solid; }
.layer.ne { color: #1c7ed6; }
.layer.syntax { color: #c2255c; }
.schemes { display: flex; flex-wrap: wrap; gap: 24px; }
figure { margin: 8px 0; }
figcaption { font-weight: 600; margin-bottom: 4px; }
.diagram { overflow-x: auto; max-width: 100%; }
.example { border-left: 3px solid #ccc; padding: 2px 10px; margin: 8px 0; }
.legend li { margin: 2px 0; }
"""

LEGEND = """
<ul class="legend">
<li><b>Schemes</b> are generic trees: placeholder words (<code>Name₁</code> a
capitalised name word, <code>GEO</code> a generic place noun such as
<code>vald</code>, <code>küla</code>, <code>linn</code>, <code>Noun</code> a
lowercase noun) with POS, case and a real example word under each. Case
<code>local</code> = in, el, ill, ad, abl, all, ter, es, ab, kom, tr.</li>
<li><b>Before:</b> the tagged span is highlighted; its arcs to outside words are
dashed. Blue boxes are NEs with their type. <b>After:</b> the NEs after the fix;
arcs the fix changes are green.</li>
<li><b>Arcs</b> point from the head to the dependent; the label is the
dependent's deprel.</li>
<li><b>Labelled:</b> 10 random spans per subgroup, labelled blind to the subgroup
(NE only, not the parse); anything but <code>ok</code> counts as an error. The
CI is a Wilson interval.</li>
</ul>
"""


def load_labels() -> pd.DataFrame:
    """Labelled rows of every examples_loc_loc_*.csv (unlabelled rows left out)."""
    files = [
        p
        for p in sorted(SUB.glob("examples_loc_loc_*.csv"))
        if not p.stem.endswith("_key")
    ]
    lab = pd.concat(pd.read_csv(p, keep_default_na=False) for p in files)
    return lab[lab["ne"] != ""].reset_index(drop=True)


def load_example_sentences(text_ids) -> dict:
    want = sorted({int(t) for t in text_ids})
    out = {}
    for f in sorted((ROOT / "data/full").glob("part_*.parquet")):
        lo, hi = (int(x) for x in f.stem.split("_")[1:])
        ids = [t for t in want if lo <= t < hi]
        if ids:
            out.update(load_sentences(f, ids))
    return out


def examples_html(rows: pd.DataFrame, sentences: dict) -> str:
    if rows.empty:
        return ""
    parts = ["<details><summary>labelled examples</summary>"]
    for r in rows.itertuples():
        s = sentences[r.text_id]
        span = sorted(s["ne_words"][r.ne_index])
        fix = r.ne_fix if isinstance(r.ne_fix, str) else ""
        parts.append(
            f"<div class='example'><b>{html.escape(r.ne_text)}</b> – "
            f"<code>{html.escape(r.ne)}</code> {html.escape(fix)}"
            f"<div class='diagram'>{record_svg(s, span, window_size=3)}</div></div>"
        )
    parts.append("</details>")
    return "\n".join(parts)


def summary_html(entries, stats) -> str:
    head = (
        "<tr><th>id</th><th>title</th><th>status</th><th>fix</th>"
        "<th>spans</th><th>share</th><th>wrong / labelled</th></tr>"
    )
    rows = []
    for e in entries:
        s = stats[e.id]
        fix = "; ".join(f"{a.name} ({a.layer})" for a in e.actions) or "–"
        wrong = f"{s['n_errors']}/{s['n_labelled']}" if s["n_labelled"] else "–"
        rows.append(
            f"<tr><td><a href='#{e.id}'>{e.id}</a></td><td>{html.escape(e.title)}</td>"
            f"<td>{e.status}</td><td>{html.escape(fix)}</td>"
            f"<td class='num'>{s['n_spans']:,}</td><td class='num'>{s['share']:.1%}</td>"
            f"<td class='num'>{wrong}</td></tr>"
        )
    status = "".join(
        f"<li><b>{k}</b>: {html.escape(v)}</li>" for k, v in STATUS.items()
    )
    return f"<table>{head}{''.join(rows)}</table><ul>{status}</ul>"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--n-examples", type=int, default=4, help="per entry")
    parser.add_argument("--spans", type=Path, default=SPANS)
    args = parser.parse_args()

    spans = pd.read_parquet(args.spans)
    labels = load_labels()
    sentences = load_example_sentences(labels["text_id"])

    stats, cards = {}, []
    covered = pd.Series(0, index=spans.index)
    for e in ENTRIES:
        mask = e.select(spans)
        covered += mask
        stats[e.id] = entry_stats(e, spans, labels)
        keys = set(zip(spans.text_id[mask], spans.ne_index[mask]))
        rows = labels[[k in keys for k in zip(labels.text_id, labels.ne_index)]]
        cards.append(
            entry_html(
                e, stats[e.id], examples_html(rows.head(args.n_examples), sentences)
            )
        )
    if not (covered == 1).all():
        raise SystemExit(
            f"entries must cover every span exactly once: {(covered == 0).sum()} "
            f"uncovered, {(covered > 1).sum()} covered twice"
        )

    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Pattern catalogue: {html.escape(PATTERN)}</title><style>{CSS}</style></head>
<body>
<h1>Pattern catalogue: <code>{html.escape(PATTERN)}</code></h1>
<p>Two-word LOC spans whose words are both roots (attached outside the span):
{len(spans):,} spans in Koondkorpus (full_nochat). Generated {date.today()}.</p>
{LEGEND}
{summary_html(ENTRIES, stats)}
{"".join(cards)}
</body></html>"""
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(page, encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
