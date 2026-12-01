import pandas as pd

from ne_syntax_consistency.titles import lemma_table, norm_lemma, title_candidates


def _sentence(words, pos, lemma, head, deprel, ne_tag, ne_words):
    return {
        "text_id": 0,
        "words": words,
        "pos": pos,
        "lemma": lemma,
        "head": head,
        "deprel": deprel,
        "ne_tag": ne_tag,
        "ne_words": ne_words,
    }


# keemia professor Jaan Kala ütles: UD shape, Jaan (head of the flat name) is
# appos of professor, keemia nmod of professor
PROF = _sentence(
    ["keemia", "professor", "Jaan", "Kala", "ütles"],
    ["S", "S", "H", "H", "V"],
    ["keemia", "professor", "Jaan", "Kala", "ütlema"],
    [2, 5, 2, 3, 0],
    ["nmod", "nsubj", "appos", "flat", "root"],
    ["PER"],
    [[2, 3]],
)


def test_title_before_multiword_name():
    (row,) = title_candidates(PROF)
    assert row["title_lemma"] == "professor"
    assert not row["inside"]
    assert (row["arc_dir"], row["arc_deprel"], row["arc_word"]) == (
        "title_head",
        "appos",
        "Jaan",
    )
    assert row["modifiers"] == "keemia/nmod"
    assert row["context"] == "keemia professor [[Jaan Kala]] ütles"


def test_appos_on_last_name_word_still_found():
    s = dict(
        PROF, head=[2, 5, 4, 2, 0], deprel=["nmod", "nsubj", "flat", "appos", "root"]
    )
    (row,) = title_candidates(s)
    assert (row["arc_dir"], row["arc_word"]) == ("title_head", "Kala")


def test_title_inside_span():
    # [dr Kask] tuli : dr -> Kask flat
    s = _sentence(
        ["dr", "Kask", "tuli"],
        ["Y", "H", "V"],
        ["dr", "Kask", "tulema"],
        [3, 1, 0],
        ["nsubj", "flat", "root"],
        ["PER"],
        [[0, 1]],
    )
    (row,) = title_candidates(s)
    assert row["inside"] and row["title_lemma"] == "dr"
    assert (row["arc_dir"], row["arc_deprel"]) == ("title_head", "flat")
    assert row["context"] == "[[dr Kask]] tuli"


def test_proper_nouns_are_not_candidates():
    # Peatreener Jim (title tagged H), Lennart [Meri] (name part), [Jim Smith]
    s = _sentence(
        ["Peatreener", "Jim", "ja", "Lennart", "Meri"],
        ["H", "H", "J", "H", "H"],
        ["Peatreener", "Jim", "ja", "Lennart", "Meri"],
        [0, 1, 5, 5, 1],
        ["root", "appos", "cc", "flat", "conj"],
        ["PER", "PER"],
        [[1], [3, 4]],
    )
    assert list(title_candidates(s)) == []


def test_name_head_and_no_arc():
    # isa Toivo sõnul: Toivo is not attached to isa, isa nmod of Toivo
    s = _sentence(
        ["isa", "Toivo", "sõnul"],
        ["S", "H", "K"],
        ["isa", "Toivo", "sõnul"],
        [2, 3, 0],
        ["nmod", "nmod", "root"],
        ["PER"],
        [[1]],
    )
    (row,) = title_candidates(s)
    assert (row["arc_dir"], row["arc_deprel"]) == ("name_head", "nmod")
    s["head"] = [3, 3, 0]
    (row,) = title_candidates(s)
    assert (row["arc_dir"], row["arc_deprel"]) == ("none", "")


def test_norm_lemma():
    assert norm_lemma("hüüd_nimi") == "hüüdnimi"
    assert norm_lemma("Professor") == "professor"


def test_lemma_table_counts():
    rows = list(title_candidates(PROF)) * 3
    rows.append(dict(rows[0], ne_tag="ORG", arc_dir="none", arc_deprel=""))
    t = lemma_table(pd.DataFrame(rows)).set_index("title_lemma")
    r = t.loc["professor"]
    assert (r["n"], r["n_PER"], r["n_ORG"], r["n_LOC"]) == (4, 3, 1, 0)
    assert r["share_appos"] == 0.75 and r["share_no_arc"] == 0.25
    assert r["top_modifiers"] == "keemia/nmod (4)"


# fake WordNet: lemma -> list of sense closures
WN = {
    "professor": [{"professor.n.01", "õppejõud.n.01", "hing.n.01", "elusolend.n.01"}],
    "nõunik": [{"nõunik.n.01", "hing.n.01", "elusolend.n.01"}],
    "prints": [{"prints.n.01", "elusolend.n.01"}],
    "koer": [
        {"kodukoer.n.01", "loom.n.01", "elusolend.n.01"},
        {"kaak.n.01", "hing.n.01"},
    ],
    "näide": [{"eksempel.n.01", "info.n.01"}],
    "nimi": [{"nimetus.n.01"}],
    "käsi": [{"käsi.n.01", "kehaosa.n.01"}, {"töökäsi.n.01", "hing.n.01"}],
    "produtsent": [
        {"autotroof.n.01", "taim.n.01", "elusolend.n.01"},
        {"produtsent.n.02", "hing.n.01", "elusolend.n.01"},
    ],
    "kindralmajor": [{"kindralmajor.n.01", "auaste.n.01"}],
    "režissöör": [{"filmilavastaja.n.01", "hing.n.01"}],
    "soomlane": [{"soomlane.n.01", "elanik.n.02"}],
    "teadlane": [{"teadlane.n.01", "hing.n.01"}],
}


def _senses(lemma):
    return WN.get(lemma, [])


def _row(lemma, n=100, inside=0.0, name_case=0.0, y=0.0, appos=1.0):
    return {
        "title_lemma": lemma,
        "share_appos": appos,
        "n": n,
        "share_inside": inside,
        "share_name_case": name_case,
        "share_Y": y,
    }


def test_categorise():
    from ne_syntax_consistency.titles import categorise

    cases = {
        "professor": ("role", "", "professor"),
        "julgeolekunõunik": ("role", "", "nõunik"),
        "pr-nõunik": ("role", "", "nõunik"),
        "prints": ("role", "", "prints"),
        "koer": ("", "not_person", "koer"),
        "näide": ("", "not_person", "näide"),
        "eüt": ("", "not_in_wordnet", ""),
        "vend": ("kinship", "", ""),
        "kasupoeg": ("kinship", "", ""),
        "härra": ("honorific", "", ""),
        "soomlane": ("group", "", "soomlane"),
        "keskerakondlane": ("group", "", ""),
        "teadlane": ("role", "", "teadlane"),
        "tšehh": ("group", "", ""),
        "kindralmajor": ("role", "", "kindralmajor"),
        "rezhissöör": ("role", "", "režissöör"),
        "produtsent": ("role", "", "produtsent"),
    }
    for lemma, want in cases.items():
        assert categorise(_row(lemma), _senses) == want, lemma
    assert categorise(_row("vili", inside=0.96), _senses)[1] == "inside_span"
    assert categorise(_row("kurt", name_case=0.9), _senses)[1] == "name_case"
    assert categorise(_row("dr", y=1.0), _senses) == ("honorific", "", "")
    assert categorise(_row("o", y=1.0), _senses)[1] == "abbreviation"
    # closed lists before the noise filters: [[hr Kask]] is mostly inside
    assert categorise(_row("hr", y=1.0, inside=0.9), _senses)[0] == "honorific"
    # second-sense person needs appos
    assert categorise(_row("käsi", appos=0.2), _senses)[1] == "not_person"
    assert categorise(_row("produtsent", appos=0.4), _senses)[1] == "not_person"


def test_catalogue_marks_rare():
    from ne_syntax_consistency.titles import catalogue

    t = pd.DataFrame([_row("professor", n=50), _row("nõunik", n=5)])
    out = catalogue(t, _senses, min_n=20)
    assert out["category"].tolist() == ["role", ""]
    assert out["drop"].tolist() == ["", "rare"]


def test_name_case_ignores_sentence_start():
    s = dict(PROF, words=["Keemia", "Professor", "Jaan", "Kala", "ütles"])
    rows = list(title_candidates(s))
    s0 = _sentence(
        ["Kolleeg", "Kala", "."],
        ["S", "H", "Z"],
        ["kolleeg", "Kala", "."],
        [0, 1, 1],
        ["root", "appos", "punct"],
        ["PER"],
        [[1]],
    )
    t = lemma_table(pd.DataFrame(rows + list(title_candidates(s0)))).set_index(
        "title_lemma"
    )
    assert t.loc["professor", "share_name_case"] == 1.0
    assert t.loc["kolleeg", "share_name_case"] == 0.0


def test_term_lists_round_trip(tmp_path):
    from ne_syntax_consistency.titles import title_terms, write_term_lists

    kept = pd.DataFrame(
        {
            "title_lemma": ["professor", "dr", "vend", "soomlane", "president"],
            "category": ["role", "honorific", "kinship", "group", "role"],
        }
    )
    sizes = write_term_lists(kept, tmp_path)
    assert sizes == {"role": 2, "kinship": 1, "honorific": 1, "group": 1}
    assert (tmp_path / "role-terms.txt").read_text() == "president\nprofessor\n"
    assert title_terms("role", data=tmp_path) == {"president", "professor"}
    assert len(title_terms(data=tmp_path)) == 5
