"""Catalogue of NE–syntax inconsistency patterns, with before/after schemes.

An `Entry` describes one pattern (or subgroup of one): which spans it covers
(`select`, a mask over a span table), what is wrong, the fix (`Action`s, each
on the NE or the syntax layer) and two `Scheme`s: the generic shape before and
after the fix. A scheme is a small tree of placeholder words (`Name₁`, `Verb`,
`GEO`) with a row of real example words under it, drawn with `syntax_vis`.

Token positions and heads in schemes are 1-based, as in CoNLL-U (0 = root).
"""

import html
import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field

import pandas as pd

from ne_syntax_consistency.syntax_vis import Box, Row, SentenceModel, render_svg

CHANGED = "#2b8a3e"  # colour of arcs the fix changes

# what happens to the flagged spans of an entry
STATUS = {
    "fix": "fix rule: the action can be applied automatically",
    "flag": "flag only: inconsistent, but the fix needs a person or a lexicon",
    "exception": "exception: consistent as it is, do not flag",
}


@dataclass(frozen=True)
class Tok:
    """A scheme word. `head` is 1-based, 0 = root; `example` is a real word."""

    word: str
    pos: str
    case: str
    deprel: str
    head: int
    example: str = ""


@dataclass(frozen=True)
class Scheme:
    """Placeholder tree; `nes` are (first, last, type), 1-based and inclusive.

    `span`: the words to highlight (the tagged span in a "before" scheme).
    `changed`: 1-based positions of the words whose arc the fix changes.
    """

    tokens: tuple[Tok, ...]
    nes: tuple[tuple[int, int, str], ...]
    span: tuple[int, ...] = ()
    changed: frozenset[int] = frozenset()

    def __post_init__(self) -> None:
        n = len(self.tokens)
        for t in self.tokens:
            if not 0 <= t.head <= n:
                raise ValueError(f"head {t.head} of {t.word!r} outside 0..{n}")
        for first, last, _ in self.nes:
            if not 1 <= first <= last <= n:
                raise ValueError(f"NE ({first}, {last}) outside 1..{n}")


@dataclass(frozen=True)
class Action:
    """One step of a fix. `layer` is "NE" or "syntax"."""

    name: str
    layer: str
    note: str = ""


@dataclass(frozen=True)
class Entry:
    id: str
    pattern: str
    title: str
    status: str  # key of STATUS
    where: str  # condition in words
    problem: str
    actions: tuple[Action, ...]
    before: Scheme
    after: Scheme
    select: Callable[[pd.DataFrame], pd.Series]
    notes: tuple[str, ...] = field(default=())

    def __post_init__(self) -> None:
        if self.status not in STATUS:
            raise ValueError(f"unknown status {self.status!r}")


def scheme_model(scheme: Scheme) -> SentenceModel:
    """`syntax_vis` model of a scheme (0-based inside)."""
    t = scheme.tokens
    rows = [Row("pos", tuple(x.pos for x in t)), Row("case", tuple(x.case for x in t))]
    if any(x.example for x in t):
        rows.append(Row("e.g.", tuple(x.example for x in t)))
    return SentenceModel(
        words=tuple(x.word for x in t),
        heads=tuple(x.head - 1 if x.head else None for x in t),
        deprels=tuple(x.deprel for x in t),
        rows=tuple(rows),
        boxes=tuple(Box(a - 1, b, tag) for a, b, tag in scheme.nes),
        highlight=frozenset(i - 1 for i in scheme.span),
    )


_ARC = re.compile(
    r'<g class="arc[^"]*"(?: data-head="\d+")? data-dependent="(\d+)">.*?</g>',
    re.DOTALL,
)


def _recolour(svg: str, dependents: set[int]) -> str:
    """Draw the arcs into `dependents` (0-based) in the CHANGED colour."""

    def sub(m: re.Match) -> str:
        if int(m.group(1)) not in dependents:
            return m.group(0)
        g = re.sub(r'(stroke|fill)="#[0-9a-fA-F]{3,6}"', rf'\1="{CHANGED}"', m.group(0))
        g = re.sub(r'stroke-width="[\d.]+"', 'stroke-width="2.2"', g)
        return re.sub(r' stroke-dasharray="[^"]*"', "", g)

    return _ARC.sub(sub, svg)


def scheme_svg(scheme: Scheme) -> str:
    svg = render_svg(scheme_model(scheme))
    return _recolour(svg, {i - 1 for i in scheme.changed})


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for k successes out of n."""
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def entry_stats(entry: Entry, spans: pd.DataFrame, labels: pd.DataFrame) -> dict:
    """Size of the entry in `spans` and its labelled error rate.

    `labels` has `text_id`, `ne_index` and `ne` (label code; anything but "ok"
    counts as an error) and must be a random sample of `spans`' subgroups.
    """
    mask = entry.select(spans)
    keys = set(zip(spans.text_id[mask], spans.ne_index[mask]))
    lab = labels[[k in keys for k in zip(labels.text_id, labels.ne_index)]]
    n = len(lab)
    k = int((lab["ne"] != "ok").sum())
    lo, hi = wilson(k, n)
    return {
        "n_spans": int(mask.sum()),
        "share": mask.mean(),
        "n_labelled": n,
        "n_errors": k,
        "error_rate": k / n if n else math.nan,
        "ci_low": lo,
        "ci_high": hi,
        "labels": lab["ne"].value_counts().to_dict(),
    }


def _e(text: str) -> str:
    return html.escape(str(text))


def _code(text: str) -> str:
    """Escape, then show `backticked` parts as <code>."""
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", _e(text))


def ne_text(scheme: Scheme) -> str:
    """The scheme's NEs as text: `[[Name₁ Name₂]] LOC`."""
    w = [t.word for t in scheme.tokens]
    return " · ".join(f"[[{' '.join(w[a - 1 : b])}]] {tag}" for a, b, tag in scheme.nes)


def entry_html(entry: Entry, stats: dict, examples: str = "") -> str:
    """One catalogue card: condition, problem, fix, before/after, numbers."""
    actions = (
        "".join(
            f"<li><b>{_e(a.name)}</b> <span class='layer {a.layer.lower()}'>"
            f"{_e(a.layer)}</span>{' – ' + _code(a.note) if a.note else ''}</li>"
            for a in entry.actions
        )
        or "<li>none</li>"
    )
    if stats["n_labelled"]:
        labels = ", ".join(f"{k} {v}" for k, v in sorted(stats["labels"].items()))
        rate = (
            f"{stats['n_errors']}/{stats['n_labelled']} wrong "
            f"({stats['error_rate']:.0%}, 95% CI {stats['ci_low']:.0%}–"
            f"{stats['ci_high']:.0%}); labels: {labels}"
        )
    else:
        rate = "not labelled"
    notes = "".join(f"<li>{_code(n)}</li>" for n in entry.notes)
    return f"""
<section class="entry {entry.status}" id="{_e(entry.id)}">
<h2>{_e(entry.id)} · {_e(entry.title)} <span class="status">{_e(entry.status)}</span></h2>
<table class="facts">
<tr><th>pattern</th><td><code>{_e(entry.pattern)}</code></td></tr>
<tr><th>where</th><td>{_code(entry.where)}</td></tr>
<tr><th>problem</th><td>{_code(entry.problem)}</td></tr>
<tr><th>fix</th><td><ul>{actions}</ul></td></tr>
<tr><th>size</th><td>{stats["n_spans"]:,} spans ({stats["share"]:.1%} of the pattern)</td></tr>
<tr><th>labelled</th><td>{rate}</td></tr>
</table>
<div class="schemes">
<figure><figcaption>before: {_e(ne_text(entry.before))}</figcaption>
<div class="diagram">{scheme_svg(entry.before)}</div></figure>
<figure><figcaption>after: {_e(ne_text(entry.after))}</figcaption>
<div class="diagram">{scheme_svg(entry.after)}</div></figure>
</div>
{f"<ul class='notes'>{notes}</ul>" if notes else ""}
{examples}
</section>"""
