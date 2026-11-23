from ne_syntax_consistency.place_terms import (
    is_house_number,
    norm_lemma,
    read_terms,
    terms,
)


def test_read_terms_skips_blanks_and_comments(tmp_path):
    p = tmp_path / "a.txt"
    p.write_text("# comment\nTänav\n\n tee \n", encoding="utf-8")
    assert read_terms(p) == {"tänav", "tee"}


def test_terms_unions_files(tmp_path):
    (tmp_path / "a.txt").write_text("vald\n", encoding="utf-8")
    (tmp_path / "b.txt").write_text("küla\nvald\n", encoding="utf-8")
    assert terms("a.txt", "b.txt", data=tmp_path) == {"vald", "küla"}


def test_house_number():
    for w in ["13", "1a", "13/2", "5-7", "51A"]:
        assert is_house_number(w), w
    for w in ["", "a13", "1983.", "13,5", "teel"]:
        assert not is_house_number(w), w


def test_norm_lemma_reads_adverb_teel_as_tee():
    assert norm_lemma("teel") == "tee"
    assert norm_lemma("Tänav") == "tänav"
