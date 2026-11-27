import math

import pandas as pd
import pytest

from ne_syntax_consistency.catalogue import (
    CHANGED,
    Entry,
    Scheme,
    Tok,
    entry_html,
    entry_spans,
    entry_stats,
    ne_text,
    scheme_model,
    scheme_svg,
    wilson,
)
from ne_syntax_consistency.catalogue_loc_loc import ENTRIES

TOKS = (
    Tok("Verb", "V", "", "root", 0, "tõi"),
    Tok("Name₁", "H", "ill", "obl", 1, "Eestisse"),
    Tok("Name₂", "H", "ad", "nmod", 1, "Venemaal"),
)


def test_scheme_model_is_zero_based():
    m = scheme_model(Scheme(TOKS, nes=((2, 3, "LOC"),), span=(2, 3)))
    assert m.heads == (None, 0, 0)
    assert (m.boxes[0].start, m.boxes[0].end) == (1, 3)
    assert m.highlight == {1, 2}
    assert m.rows[-1].values == ("tõi", "Eestisse", "Venemaal")


def test_scheme_checks_positions():
    with pytest.raises(ValueError):
        Scheme(TOKS, nes=((2, 4, "LOC"),))
    with pytest.raises(ValueError):
        Scheme((Tok("a", "S", "", "nmod", 5),), nes=())


def test_changed_arc_is_recoloured():
    svg = scheme_svg(Scheme(TOKS, nes=(), changed=frozenset({3})))
    assert svg.count(CHANGED) == 2  # path + arrow of one arc


def test_ne_text():
    s = Scheme(TOKS, nes=((2, 2, "LOC"), (3, 3, "LOC")))
    assert ne_text(s) == "[[Name₁]] LOC · [[Name₂]] LOC"


def test_wilson():
    lo, hi = wilson(10, 10)
    assert hi == 1.0 and 0.69 < lo < 0.73
    assert all(math.isnan(x) for x in wilson(0, 0))


def test_entry_stats_counts_only_selected_labels():
    spans = pd.DataFrame(
        {"text_id": [1, 2, 3], "ne_index": [0, 0, 0], "g": list("aab")}
    )
    labels = pd.DataFrame(
        {"text_id": [1, 2, 3], "ne_index": [0] * 3, "ne": ["ok", "type", "ok"]}
    )
    s0 = Scheme(TOKS, nes=())
    e = Entry("x", "p", "t", "fix", "", "", (), s0, s0, lambda d: d["g"] == "a")
    st = entry_stats(e, spans, labels)
    assert (st["n_spans"], st["n_labelled"], st["n_errors"]) == (2, 2, 1)
    assert st["n_arc"] == 0  # no arc column


def test_entry_stats_arc_rate_leaves_out_unclear():
    spans = pd.DataFrame({"text_id": [1, 2, 3, 4], "ne_index": [0] * 4})
    labels = spans.assign(
        ne=["ok", "ok", "boundary", "ok"],
        arc=["nmod_w2", "other", "flat_ok", "unclear"],
        annotator="Claude",
    )
    s0 = Scheme(TOKS, nes=())
    e = Entry("x", "p", "t", "fix", "", "", (), s0, s0, lambda d: d["text_id"] > 0)
    st = entry_stats(e, spans, labels)
    assert (st["n_arc"], st["arc_errors"]) == (3, 2)
    assert st["annotators"] == {"Claude": 4}
    assert "arc</th><td>2/3 wrong" in entry_html(e, st)
    assert "labelled by Claude 4" in entry_html(e, st)


def test_loc_loc_entries_have_unique_ids():
    ids = [e.id for e in ENTRIES]
    assert len(ids) == len(set(ids))


def test_merge_right_tests_next_word(monkeypatch):
    import ne_syntax_consistency.catalogue_loc_loc as cat

    monkeypatch.setattr(cat, "merge_right_terms", lambda: frozenset({"tee", "keskus"}))
    d = pd.DataFrame(
        {
            "next_lemma": ["teel", "keskus", "turniir", "13"],
            "next_word": ["teel", "keskuses", "turniiri", "13"],
        }
    )
    assert cat.merge_right(d).tolist() == [True, True, False, True]


def test_gold_nes_reads_boundaries_and_ignores_types():
    from ne_syntax_consistency.catalogue import gold_nes

    row = {"ne_text": "Tallinnas Sakala", "ne_fix": ""}
    assert gold_nes({**row, "ne": "ok"}) == {"TallinnasSakala"}
    assert gold_nes({**row, "ne": "type", "ne_fix": "ORG"}) == {"TallinnasSakala"}
    assert gold_nes({**row, "ne": "not_ne"}) == set()
    fix = "[[Tallinnas]] LOC / [[Sakala keskuses]] ORG"
    assert gold_nes({**row, "ne": "boundary", "ne_fix": fix}) == {
        "Tallinnas",
        "Sakalakeskuses",
    }
    assert gold_nes({**row, "ne": "boundary", "ne_fix": "?"}) is None
    assert gold_nes({**row, "ne": "unclear"}) is None


def test_fix_stats_compares_fix_with_labels():
    from ne_syntax_consistency.catalogue import fix_stats

    rows = pd.DataFrame(
        {
            "ne_text": ["USA-s Vermontis", "Moskva Spartakisse", "Eesti Vene", "X Y"],
            "w1": ["USA-s", "Moskva", "Eesti", "X"],
            "w2": ["Vermontis", "Spartakisse", "Vene", "Y"],
            "ne": ["boundary", "type", "boundary", "unclear"],
            "ne_fix": ["[[USA-s]] LOC / [[Vermontis]] LOC", "ORG", "[[Eesti]] LOC", ""],
        }
    )
    s0 = Scheme(TOKS, nes=())
    e = Entry("x", "p", "t", "fix", "", "", (), s0, s0, lambda d: d["ne"] != "")
    assert fix_stats(e, rows) == {}
    e = Entry(
        "x",
        "p",
        "t",
        "fix",
        "",
        "",
        (),
        s0,
        s0,
        lambda d: d["ne"] != "",
        fix_nes=lambda r: [r["w1"], r["w2"]],
    )
    st = fix_stats(e, rows)
    assert (st["n_fix"], st["fix_right"]) == (3, 1)
    assert st["fix_wrong"] == ["Moskva Spartakisse", "Eesti Vene"]
    assert "fix check</th><td>1/3 right" in entry_html(e, {**_stats0(), **st})


def _stats0():
    return {"n_spans": 4, "share": 1.0, "n_labelled": 0}


def test_entry_spans_selects_and_adds_fix():
    spans = pd.DataFrame(
        {
            "text_id": [1, 2, 3],
            "ne_index": [0, 1, 0],
            "w1": list("abc"),
            "w2": list("xyz"),
            "g": list("aab"),
        }
    )
    e = Entry(
        "X",
        "P",
        "t",
        "fix",
        "",
        "",
        (),
        Scheme(TOKS, ()),
        Scheme(TOKS, ()),
        select=lambda d: d["g"] == "a",
        fix_nes=lambda r: [r["w1"], r["w2"]],
    )
    out = entry_spans(e, spans)
    assert list(out.columns[:3]) == ["entry", "status", "fix"]
    assert out["text_id"].tolist() == [1, 2]
    assert out["fix"].tolist() == ["a | x", "b | y"]
    flag = Entry(
        "Y",
        "P",
        "t",
        "flag",
        "",
        "",
        (),
        Scheme(TOKS, ()),
        Scheme(TOKS, ()),
        select=lambda d: d["g"] == "c",
    )
    assert entry_spans(flag, spans).empty
