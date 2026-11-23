import math

import pandas as pd
import pytest

from ne_syntax_consistency.catalogue import (
    CHANGED,
    Entry,
    Scheme,
    Tok,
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
