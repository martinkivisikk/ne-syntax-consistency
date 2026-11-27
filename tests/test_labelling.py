import pandas as pd

from ne_syntax_consistency.labelling import (
    boundary_suggestion,
    first_unlabelled,
    join_note,
    load_labels,
    problem,
    save_labels,
    split_note,
)


def test_note_check_prefix_roundtrip():
    assert join_note(True, " metonymy ") == "CHECK: metonymy"
    assert join_note(False, "x") == "x"
    assert split_note("CHECK: metonymy") == (True, "metonymy")
    assert split_note(join_note(True, "")) == (True, "")
    assert split_note("plain") == (False, "plain")


def test_problem_follows_guidelines():
    assert problem(None, "", "", "PER") == "choose an ne value"
    assert problem("ok", "", "", "PER") is None
    assert problem("ok", "LOC", "", "PER") is not None  # fix only for type/boundary
    assert problem("type", "LOC", "", "PER") is None
    assert problem("type", "PER", "", "PER") is not None  # same as the tag
    assert problem("type", "MISC", "", "PER") is not None  # outside the tagset
    assert problem("boundary", "[[EMÜ]] ORG", "", "PER") is None
    assert problem("boundary", "EMÜ", "", "PER") is not None
    assert problem("not_ne", "", "", "PER") is not None  # needs a reason
    assert problem("not_ne", "", "outside tagset: product", "PER") is None
    assert problem("unclear", "", "CHECK: ", "PER") is not None


def test_boundary_suggestion_strips_edge_punctuation():
    assert boundary_suggestion("/ EMÜ", "PER") == "[[EMÜ]] PER"
    assert boundary_suggestion("' Aspromonte", "PER") == "[[Aspromonte]] PER"
    assert boundary_suggestion("O ' Neal", "PER") == "[[O ' Neal]] PER"


def test_save_and_load_keep_empty_labels(tmp_path):
    path = tmp_path / "ex.csv"
    df = pd.DataFrame(
        {"text_id": [1, 2], "ne": ["ok", ""], "ne_fix": ["", ""], "note": ["", ""]}
    )
    save_labels(df, path)
    back = load_labels(path)
    assert back["ne"].tolist() == ["ok", ""]
    assert back["note"].tolist() == ["", ""]
    assert first_unlabelled(back) == 1
    assert not (tmp_path / "ex.csv.tmp").exists()


def test_problem_checks_cause_only_in_multiroot_files():
    # no cause column: cause is not asked for
    assert problem("ok", "", "", "PER") is None
    # cause column, nothing chosen
    assert problem("ok", "", "", "PER", None) == "choose a cause"
    assert problem("ok", "", "", "PER", "parse") is None
    assert problem("ok", "", "", "PER", "ne") is not None  # one name: not an NE split
    assert problem("type", "LOC", "", "PER", "both") is not None
    assert problem("boundary", "[[A]] PER / [[B]] PER", "", "PER", "ne") is None
    assert problem("boundary", "[[A]] PER", "", "PER", "both") is None
    assert problem("boundary", "[[A]] PER", "", "PER", "parse") is not None
    assert problem("not_ne", "", "outside tagset: album", "PER", "parse") is None
    assert problem("unclear", "", "foreign", "PER", "unclear") is None


def test_cause_column_roundtrip(tmp_path):
    from ne_syntax_consistency.labelling import label_columns

    path = tmp_path / "ex.csv"
    df = pd.DataFrame({"ne": ["ok"], "ne_fix": [""], "cause": ["parse"], "note": [""]})
    save_labels(df, path)
    back = load_labels(path)
    assert label_columns(back) == ("ne", "ne_fix", "note", "cause")
    assert back["cause"].tolist() == ["parse"]
    assert label_columns(back.drop(columns="cause")) == ("ne", "ne_fix", "note")


def test_problem_checks_arc_only_in_arc_files():
    # no arc column: arc is not asked for
    assert problem("ok", "", "", "LOC") is None
    assert problem("ok", "", "", "LOC", arc=None) == "choose an arc value"
    assert problem("ok", "", "", "LOC", arc="nmod_w2") is None
    assert problem("ok", "", "", "LOC", arc="other") is not None  # needs arc_fix
    assert problem("ok", "", "", "LOC", arc="other", arc_fix="nmod -> X") is None
    assert problem("ok", "", "", "LOC", arc="nmod_w2", arc_fix="x") is not None
    # a right flat to the previous word means the span is cut
    assert problem("ok", "", "", "LOC", arc="flat_ok") is not None
    assert problem("type", "ORG", "", "LOC", arc="flat_ok") is not None
    assert problem("boundary", "[[A B C]] LOC", "", "LOC", arc="flat_ok") is None
    # the ne check comes first
    assert problem(None, "", "", "LOC", arc=None) == "choose an ne value"


def test_arc_columns_roundtrip_and_judged_arc(tmp_path):
    from ne_syntax_consistency.labelling import judged_arc, label_columns

    path = tmp_path / "ex.csv"
    df = pd.DataFrame(
        {"ne": [""], "ne_fix": [""], "note": [""], "arc": [""], "arc_fix": [""]}
    )
    save_labels(df, path)
    back = load_labels(path)
    assert label_columns(back) == ("ne", "ne_fix", "note", "arc", "arc_fix")
    assert back["arc"].tolist() == [""]

    record = {
        "words": ["Tartumaa", "Kambja", "vald", "katsetab"],
        "head": [4, 1, 4, 0],
        "deprel": ["nsubj", "flat", "nsubj", "root"],
    }
    assert judged_arc(record, [1, 2]) == "Tartumaa —flat→ Kambja"
    assert judged_arc(record, [3]) == "ROOT —root→ katsetab"
