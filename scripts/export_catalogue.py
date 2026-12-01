"""Write the LOC + LOC pattern catalogue as one standalone HTML page.

    uv run python scripts/export_catalogue.py

Reads the entries in `ne_syntax_consistency.catalogue_loc_loc`, the spans of
scripts/loc_loc_subgroups.py (--spans, default the run with the place-term lists
in results/loc_loc/subgroups_lists/), the blind labels in results/loc_loc/subgroups/ and
Claude's labels in results/loc_loc/claude_labels/ (*_claude.csv) and the example
sentences from data/full, and writes results/loc_loc/catalogue/loc_loc.html: a
summary table, the weighted error rate and the precision/recall of the flag
sets, then one card per entry with the condition, problem, fix, generic
before/after schemes, size, labelled error rate, fix check and real examples.

An entry's labels are the labelled spans that fall in it, except the files in
NOT_RANDOM, which are not a random sample of the listed entries.
"""

import argparse
import html
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from ne_syntax_consistency.catalogue import STATUS, entry_html, entry_stats, fix_stats
from ne_syntax_consistency.catalogue_loc_loc import ENTRIES, PATTERN
from ne_syntax_consistency.labelling import load_sentences
from ne_syntax_consistency.viz import record_svg

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / "results/loc_loc/subgroups"  # labels (examples_loc_loc_*.csv)
CLAUDE = ROOT / "results/loc_loc/claude_labels"
# spans grouped with the place-term lists (loc_loc_subgroups.py --out ...)
SPANS = ROOT / "results/loc_loc/subgroups_lists/loc_loc_spans.parquet"
OUT = ROOT / "results/loc_loc/catalogue/loc_loc.html"
# label files that are not a random sample of some entries: b1b_b2b was drawn
# from B2b split by the nmod arc, before B2a/B2b were split by the next word
NOT_RANDOM = {"examples_loc_loc_b1b_b2b": {"B2a", "B2b"}}
N_BOOT = 10_000  # stratified bootstrap draws, as in notebook 05
SEED = 1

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
<code>sem</code> = a semantic (adverbial) case: one of the six local cases (in,
el, ill, ad, abl, all) or ter, es, ab, kom, tr.</li>
<li><b>Before:</b> the tagged span is highlighted; its arcs to outside words are
dashed. Blue boxes are NEs with their type. <b>After:</b> the NEs after the fix;
arcs the fix changes are green.</li>
<li><b>NE fixes</b> change span boundaries only (split, merge, extend, trim);
the types stay as tagged for now.</li>
<li><b>Arcs</b> point from the head to the dependent; the label is the
dependent's deprel.</li>
<li><b>Labelled:</b> random spans per entry (10 for most, more for A2, B1b,
B2a, B2b), labelled for the NE; anything but <code>ok</code> (including a wrong
type) counts as an error. The CI is a Wilson interval. The first 10 per entry
come from one mixed sample of all subgroups, labelled blind to the subgroup;
the extra spans (A2, B1b, B2a, B2b) come from samples drawn for those entries,
so the labeller knew which entries they were from. Where a card gives an
<b>arc</b> rate, the same spans were also labelled for one named arc (wrong =
another head or deprel is correct; <code>unclear</code> left out).</li>
<li><b>Fix check</b> (fix entries with an NE fix): how many labelled spans get
exactly the labelled boundaries from the fix (types ignored; an <code>ok</code>
or <code>type</code> span counts as wrong, since the fix would change a correct
boundary). The error rate says the NE is wrong; the fix check says whether the
automatic fix repairs it.</li>
</ul>
"""


def _read(files, annotator: str) -> pd.DataFrame:
    lab = pd.concat(
        pd.read_csv(p, keep_default_na=False).assign(source=p.stem, annotator=annotator)
        for p in files
    )
    return lab[lab["ne"] != ""]


def load_labels() -> pd.DataFrame:
    """Labelled rows of every examples_loc_loc_*.csv (Martin) and of
    claude_labels/*_claude.csv (Claude) for spans Martin has not labelled."""
    own = _read(
        [
            p
            for p in sorted(SUB.glob("examples_loc_loc_*.csv"))
            if not p.stem.endswith("_key")
        ],
        "Martin",
    )
    files = sorted(CLAUDE.glob("*_claude.csv"))
    if not files:
        return own.reset_index(drop=True)
    claude = _read(files, "Claude")
    done = set(zip(own.text_id, own.ne_index))
    claude = claude[[k not in done for k in zip(claude.text_id, claude.ne_index)]]
    lab = pd.concat([own, claude], ignore_index=True)
    for c in ("arc", "arc_fix"):
        lab[c] = lab[c].fillna("")
    return lab


def entry_labels(entry_id: str, labels: pd.DataFrame) -> pd.DataFrame:
    """Labels usable as a random sample of the entry (NOT_RANDOM files left out)."""
    skip = [f for f, ids in NOT_RANDOM.items() if entry_id in ids]
    return labels[~labels["source"].isin(skip)]


def flag_sets(entries) -> dict[str, list[str]]:
    """Entries flagged as NE errors: every entry with an NE-layer action, and
    the same without D0 (the 17 Nov proposal; D0 is only flagged for review)."""
    ne = [e.id for e in entries if any(a.layer == "NE" for a in e.actions)]
    return {
        ", ".join(ne): ne,
        ", ".join(i for i in ne if i != "D0"): [i for i in ne if i != "D0"],
    }


def totals_html(entries, stats, errors: dict[str, np.ndarray]) -> str:
    """Weighted error rate over all spans and precision/recall of the flag sets.

    Point estimates weight each entry's labelled error rate by its size; the
    95% intervals come from a stratified bootstrap (resample each entry's
    labels). Entries labelled all wrong or all ok have zero-width bootstrap
    intervals, so the intervals understate the uncertainty."""
    ids = [e.id for e in entries]
    size = pd.Series({i: stats[i]["n_spans"] for i in ids})
    rate = pd.Series({i: errors[i].mean() for i in ids})
    rng = np.random.default_rng(SEED)
    boot = pd.DataFrame(
        {
            i: rng.choice(errors[i], (N_BOOT, len(errors[i]))).mean(axis=1) * size[i]
            for i in ids
        }
    )  # estimated erroneous spans per entry, one row per draw
    est = rate * size

    def ci(x) -> str:
        lo, hi = np.percentile(x, [2.5, 97.5])
        return f"{lo:.3f}–{hi:.3f}"

    total = est.sum()
    rows = [
        (
            f"<p>Weighted error rate over all {size.sum():,} spans: "
            f"<b>{total / size.sum():.3f}</b> (95% CI {ci(boot.sum(axis=1) / size.sum())}), "
            f"about {total:,.0f} erroneous spans.</p>"
        ),
        (
            "<table><tr><th>flagged entries</th><th>spans</th><th>precision</th>"
            "<th>recall</th></tr>"
        ),
    ]
    for name, f in flag_sets(entries).items():
        n = size[f].sum()
        prec, rec = est[f].sum() / n, est[f].sum() / total
        rows.append(
            f"<tr><td>{html.escape(name)}</td><td class='num'>{n:,}</td>"
            f"<td class='num'>{prec:.3f} ({ci(boot[f].sum(axis=1) / n)})</td>"
            f"<td class='num'>{rec:.3f} "
            f"({ci(boot[f].sum(axis=1) / boot.sum(axis=1))})</td></tr>"
        )
    rows.append(
        "</table><p>Flagged = every entry with an NE-layer action, and the same "
        "without D0. Precision: estimated erroneous spans among the flagged; "
        "recall: share of all estimated erroneous spans that are flagged. 95% CIs "
        "from a stratified bootstrap; zero width for entries labelled all wrong, "
        "so they understate the uncertainty.</p>"
    )
    checked = [i for i in ids if stats[i].get("n_fix")]
    if checked:
        right = sum(stats[i]["fix_right"] for i in checked)
        n = sum(stats[i]["n_fix"] for i in checked)
        w = sum(stats[i]["fix_right"] / stats[i]["n_fix"] * size[i] for i in checked)
        rows.append(
            f"<p>Fix check over the fix entries with an NE fix ({', '.join(checked)}; "
            f"{size[checked].sum():,} spans): {right}/{n} labelled spans get the "
            f"labelled boundaries; weighted by entry size {w / size[checked].sum():.3f}. "
            "Every entry is below the 95% that the 5% error tolerance asks for.</p>"
        )
    return "\n".join(rows)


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
        "<th>spans</th><th>share</th><th>wrong / labelled</th><th>fix right</th></tr>"
    )
    rows = []
    for e in entries:
        s = stats[e.id]
        fix = "; ".join(f"{a.name} ({a.layer})" for a in e.actions) or "–"
        wrong = f"{s['n_errors']}/{s['n_labelled']}" if s["n_labelled"] else "–"
        fixed = f"{s['fix_right']}/{s['n_fix']}" if s.get("n_fix") else "–"
        rows.append(
            f"<tr><td><a href='#{e.id}'>{e.id}</a></td><td>{html.escape(e.title)}</td>"
            f"<td>{e.status}</td><td>{html.escape(fix)}</td>"
            f"<td class='num'>{s['n_spans']:,}</td><td class='num'>{s['share']:.1%}</td>"
            f"<td class='num'>{wrong}</td><td class='num'>{fixed}</td></tr>"
        )
    status = "".join(
        f"<li><b>{k}</b>: {html.escape(v)}</li>" for k, v in STATUS.items()
    )
    return f"<table>{head}{''.join(rows)}</table><ul>{status}</ul>"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--n-examples", type=int, default=10, help="per entry")
    parser.add_argument("--spans", type=Path, default=SPANS)
    args = parser.parse_args()

    spans = pd.read_parquet(args.spans)
    labels = load_labels()
    sentences = load_example_sentences(labels["text_id"])

    stats, cards, errors = {}, [], {}
    covered = pd.Series(0, index=spans.index)
    for e in ENTRIES:
        mask = e.select(spans)
        covered += mask
        lab_e = entry_labels(e.id, labels)
        stats[e.id] = entry_stats(e, spans, lab_e)
        keys = set(zip(spans.text_id[mask], spans.ne_index[mask]))
        rows = lab_e[[k in keys for k in zip(lab_e.text_id, lab_e.ne_index)]]
        errors[e.id] = (rows["ne"] != "ok").to_numpy()
        feats = rows.merge(
            spans.drop(columns=["ne_text"]), on=["text_id", "ne_index"], how="left"
        )
        stats[e.id] |= fix_stats(e, feats)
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
{totals_html(ENTRIES, stats, errors)}
{"".join(cards)}
</body></html>"""
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(page, encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
