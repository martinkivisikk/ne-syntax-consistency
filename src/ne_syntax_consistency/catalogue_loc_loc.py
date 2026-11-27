"""Catalogue entries of the `LOC + LOC` pattern (two-word LOC, both words roots).

The masks run on a span table from scripts/loc_loc_subgroups.py (the subgroup
rules are in that script's docstring): scripts/export_catalogue.py and
scripts/catalogue_sample.py both use the run with the place-term lists
(`results/loc_loc/subgroups_lists/loc_loc_spans.parquet`).
Scheme words: `Name` a capitalised name word, `GEO` a generic place noun
(`vald`, `küla`, `linn`; the GEO lists in the script), `Noun` a lowercase noun,
`Place` a place term from street-terms.txt or facility-terms.txt
(`ne_syntax_consistency.place_terms`).
Case `sem`: a semantic (adverbial) case, i.e. one of the six local cases
(in, el, ill, ad, abl, all) or ter, es, ab, kom, tr; a word inside a place name
cannot have one before its head.
"""

from ne_syntax_consistency.catalogue import Action, Entry, Scheme, Tok
from ne_syntax_consistency.place_terms import (
    is_house_number,
    merge_right_terms,
    norm_lemma,
)

PATTERN = "LOC + LOC"


def _group(name):
    return lambda d: d["group"] == name


def _b1(same_head: bool):
    def select(d):
        same = d["w1_head"] == d["w2_head"]
        return (d["group"] == "B1_two_places") & (same if same_head else ~same)

    return select


def merge_right(d):
    """The word after the span is a street/facility term or a house number.

    Tests the next word, not the arc: in B2b the parser often attaches Name₂
    to the verb (`[[Kallavere]] teel`). Needs `next_lemma` (loc_loc_subgroups.py
    from 23 Nov on).
    """
    if "next_lemma" not in d:
        raise KeyError("spans lack next_lemma: rerun scripts/loc_loc_subgroups.py")
    terms = merge_right_terms()
    place = d["next_lemma"].map(norm_lemma).isin(terms)
    return place | d["next_word"].map(is_house_number)


def _b2(merge: bool):
    def select(d):
        m = merge_right(d)
        return (d["group"] == "B2_next_name_start") & (m if merge else ~m)

    return select


SPLIT = Action("split", "NE", "each root word becomes its own NE")


# NE texts each automatic NE fix produces for one span (a span-table row);
# the catalogue compares them with the labelled boundaries (`fix check`)
def _split(r):
    return [r["w1"], r["w2"]]


def _merge_left(r):
    # the 4 spans cut at the right edge are merged right instead (A1 note)
    if r["w2_deprel"] == "flat" and r["w1_deprel"] != "flat":
        return [f"{r['w1']} {r['w2']} {r['next_word']}"]
    return [f"{r['prev_word']} {r['w1']} {r['w2']}"]


def _split_merge_right(r):
    return [r["w1"], f"{r['w2']} {r['next_word']}"]


def _trim_right(r):
    return [r["w1"]]


ENTRIES = (
    Entry(
        id="A1",
        pattern=PATTERN,
        title="name cut at the left edge",
        status="fix",
        where="Name₁ is `flat` to the capitalised word just before the span, "
        "and that word + span is a multi-word NE elsewhere in the corpus (≥ 3×)",
        problem="the NE tagger left out the first word of the name; the syntax "
        "is fine and the extended span is one tree",
        actions=(Action("merge left over flat", "NE", "add the `flat` head Name₀"),),
        before=Scheme(
            tokens=(
                Tok("Name₀", "H", "-", "nmod", 3, "New"),
                Tok("Name₁", "H", "gen", "flat", 1, "Yorgi"),
                Tok("Word₂", "S/H", "any", "obl", 4, "osariigis"),
                Tok("Verb", "V/A", "", "acl", 0, "elav"),
            ),
            nes=((2, 3, "LOC"),),
            span=(2, 3),
        ),
        after=Scheme(
            tokens=(
                Tok("Name₀", "H", "-", "nmod", 3, "New"),
                Tok("Name₁", "H", "gen", "flat", 1, "Yorgi"),
                Tok("Word₂", "S/H", "any", "obl", 4, "osariigis"),
                Tok("Verb", "V/A", "", "acl", 0, "elav"),
            ),
            nes=((1, 3, "LOC"),),
        ),
        select=_group("A1_name_cut"),
        fix_nes=_merge_left,
        notes=(
            (
                "4 of the spans are cut at the right edge instead: `[[Rocca al]] Mare` "
                "(Name₂ `flat` to the next word); the fix is merge right over flat."
            ),
        ),
    ),
    Entry(
        id="A2",
        pattern=PATTERN,
        title="wrong flat to the word before",
        status="flag",
        where="Name₁ is `flat` to the capitalised word just before the span, "
        "and that combination is not a known NE; the second word is GEO in 87% "
        "(the rest are mostly names cut at the left edge: `RIO [[DE JANEIRO]]`, "
        "`[[Saudi Araabia]]`, `[[Tel Avivi]]`)",
        problem="mostly a parse error: the word before the span is a separate phrase "
        "(a person or vehicle name, a place in a local case, a sentence-initial word), "
        "so Name₁ should modify GEO as `nmod` instead of hanging off it with `flat`, "
        "and the NE is right (14 of 20 arcs wrong). In the rest the `flat` is right "
        "and the NE is cut at the left edge (`La [[Culata külast]]`, "
        "`RIO [[DE JANEIRO]]`): A1 cases the known-NE lexicon missed",
        actions=(
            Action(
                "re-attach Name₁ as nmod of GEO",
                "syntax",
                "head → Word₂, deprel `nmod`",
            ),
        ),
        before=Scheme(
            tokens=(
                Tok("Name₀", "H", "nom", "nmod", 3, "Tartumaa"),
                Tok("Name₁", "H", "gen", "flat", 1, "Kambja"),
                Tok("GEO", "S", "any", "nsubj", 4, "vald"),
                Tok("Verb", "V", "", "root", 0, "katsetanud"),
            ),
            nes=((2, 3, "LOC"),),
            span=(2, 3),
        ),
        after=Scheme(
            tokens=(
                Tok("Name₀", "H", "nom", "nmod", 3, "Tartumaa"),
                Tok("Name₁", "H", "gen", "nmod", 3, "Kambja"),
                Tok("GEO", "S", "any", "nsubj", 4, "vald"),
                Tok("Verb", "V", "", "root", 0, "katsetanud"),
            ),
            nes=((2, 3, "LOC"),),
            changed=frozenset({2}),
        ),
        select=_group("A2_flat_to_neighbour"),
        notes=(
            (
                "Flag, not fix: the re-attachment is right for 13 of the 20 arc labels "
                "(`nmod_w2`), one more needs another head (`Kuala` → `nmod` of "
                "`lennujaam`), and for the 6 `flat_ok` spans it would break a correct "
                "arc; those need merge left over flat, as in A1. Applying it blindly "
                "is far above the 5% error tolerance."
            ),
            (
                "Every `flat_ok` span is an NE boundary error and every NE-ok span has "
                "a wrong arc, so the NE label and the arc label agree throughout."
            ),
            (
                "Labels: the 17 Nov sample (10, NE only, Martin) and the 26 Nov sample "
                "(20, NE and arc, Claude in a separate session with "
                "`docs/prompt_a2_arc_labelling.md`; not checked by Martin). Earlier NE "
                "errors: two names cut at the left edge (`Sao`, `La`) and one merge of two "
                "entities (`Hackman [[Eesti Balti]] piirkonna`)."
            ),
        ),
    ),
    Entry(
        id="B1a",
        pattern=PATTERN,
        title="two places, same head",
        status="fix",
        where="both words are capitalised and in a semantic case, and both attach to "
        "the same outside word (usually `obl`)",
        problem="two place adverbials next to each other (`USA-s Vermontis`) "
        "were tagged as one name",
        actions=(SPLIT,),
        before=Scheme(
            tokens=(
                Tok("Name₁", "H/Y", "sem", "obl", 3, "USA-s"),
                Tok("Name₂", "H", "sem", "obl", 3, "Vermontis"),
                Tok("Verb", "V/A", "", "acl", 0, "peetud"),
            ),
            nes=((1, 2, "LOC"),),
            span=(1, 2),
        ),
        after=Scheme(
            tokens=(
                Tok("Name₁", "H/Y", "sem", "obl", 3, "USA-s"),
                Tok("Name₂", "H", "sem", "obl", 3, "Vermontis"),
                Tok("Verb", "V/A", "", "acl", 0, "peetud"),
            ),
            nes=((1, 1, "LOC"), (2, 2, "LOC")),
        ),
        select=_b1(same_head=True),
        fix_nes=_split,
    ),
    Entry(
        id="B1b",
        pattern=PATTERN,
        title="two places, different heads",
        status="fix",
        where="both words are capitalised and in a semantic case, and they attach to "
        "different outside words",
        problem="two places belonging to different phrases (`tõi Eestisse` + "
        "`Venemaal paikneva`) were tagged as one name",
        actions=(SPLIT,),
        before=Scheme(
            tokens=(
                Tok("Verb₁", "V", "", "root", 0, "tõi"),
                Tok("Name₁", "H", "sem", "obl", 1, "Eestisse"),
                Tok("Name₂", "H", "sem", "obl", 4, "Venemaal"),
                Tok("Verb₂", "A", "", "acl", 5, "paikneva"),
                Tok("Noun", "S", "gen", "nmod", 1, "kõrgrõhkkonna"),
            ),
            nes=((2, 3, "LOC"),),
            span=(2, 3),
        ),
        after=Scheme(
            tokens=(
                Tok("Verb₁", "V", "", "root", 0, "tõi"),
                Tok("Name₁", "H", "sem", "obl", 1, "Eestisse"),
                Tok("Name₂", "H", "sem", "obl", 4, "Venemaal"),
                Tok("Verb₂", "A", "", "acl", 5, "paikneva"),
                Tok("Noun", "S", "gen", "nmod", 1, "kõrgrõhkkonna"),
            ),
            nes=((2, 2, "LOC"), (3, 3, "LOC")),
        ),
        select=_b1(same_head=False),
        fix_nes=_split,
        notes=(
            (
                "Same fix as B1a; kept apart because the shape differs. In the example "
                "the head of `kõrgrõhkkonna` is simplified."
            ),
            (
                "Labelled 21: 19 splits, 2 of them with an ORG part "
                "(`[[IMDs]]` ORG, `[[KBFI-s]]` ORG); `[[Baltic Rail Services OÜ-ga]]` "
                "ORG (name cut, `Services` `flat` to `Baltic`); `Suurele Tõllule` "
                "a ship (not_ne)."
            ),
        ),
    ),
    Entry(
        id="B2a",
        pattern=PATTERN,
        title="place + start of the next name",
        status="fix",
        where="Name₁ is in a semantic case; Name₂ is capitalised, not in a semantic case, "
        "and the next word is a street or facility term (`tänav`, `tee`, `keskus`, "
        "`mõis`; street-terms.txt, facility-terms.txt) or a house number",
        problem="the span joins a place adverbial with the first word of the next "
        "name; that name's head noun (`keskuses`, `tänaval`, `mõisas`) or house "
        "number was left out",
        actions=(
            SPLIT,
            Action(
                "merge right",
                "NE",
                "Name₂ and the next word (Place or number) become one NE",
            ),
        ),
        before=Scheme(
            tokens=(
                Tok("Verb", "V", "", "root", 0, "korraldatakse"),
                Tok("Name₁", "H", "sem", "obl", 1, "Tallinnas"),
                Tok("Name₂", "H", "gen", "nmod", 4, "Sakala"),
                Tok("Noun", "S", "sem", "obl", 1, "keskuses"),
            ),
            nes=((2, 3, "LOC"),),
            span=(2, 3),
        ),
        after=Scheme(
            tokens=(
                Tok("Verb", "V", "", "root", 0, "korraldatakse"),
                Tok("Name₁", "H", "sem", "obl", 1, "Tallinnas"),
                Tok("Name₂", "H", "gen", "nmod", 4, "Sakala"),
                Tok("Noun", "S", "sem", "obl", 1, "keskuses"),
            ),
            nes=((2, 2, "LOC"), (3, 4, "LOC")),
        ),
        select=_b2(merge=True),
        fix_nes=_split_merge_right,
        notes=(
            (
                "Defined by the next word since 23 Nov (before: Name₂ `nmod` of a "
                "lowercase word to its right). The fix check is on the 16 random "
                "spans; with the 6 non-random ones from the B1b/B2b sample "
                "(`Maardu karjääris`, `Kallavere teel`, `Kentmanni 13`, `Struve 1`, "
                "`Linnamäe teel` right; `FM 100`, a radio station, wrong) merge right "
                "is right in 18/22. It fails when Name₂ is a name of its own and the "
                "place term is a common noun (`Ridasjärvitee silla`, `Tammsaare "
                "monumendi`, `Olvi tehases`). None of the older labelled non-merges "
                "(`N. Liidu päevil`, `UNESCO pärandi`, `Balti regiooni`, `Balti "
                "turniiri`, `Balti päev`) is selected."
            ),
            (
                "Natural and administrative heads (`rand`, `kallas`, `provints`, "
                "`asum`) are not merged: `Balti regiooni` shows they can be "
                "descriptive. Organisation heads (`saatkond`, `ülikool`, `klubi`) are "
                "left to B2b: merged, they would make an organisation name."
            ),
            "Vabamorf lemmatises `teel` as an adverb; it is read as `tee`.",
        ),
    ),
    Entry(
        id="B2b",
        pattern=PATTERN,
        title="place + a name in another role",
        status="fix",
        where="Name₁ is in a semantic case; Name₂ is capitalised, not in a semantic case, "
        "and the next word is neither a street/facility term nor a house number",
        problem="the span joins a place adverbial with a name that has its own role",
        actions=(SPLIT,),
        before=Scheme(
            tokens=(
                Tok("Name₁", "H", "sem", "obl", 4, "Moskvas"),
                Tok("Name₂", "H", "gen", "obl", 4, "Spartaki"),
                Tok("vastu", "K", "", "case", 2, "vastu"),
                Tok("Verb", "V", "", "root", 0, "läks"),
            ),
            nes=((1, 2, "LOC"),),
            span=(1, 2),
        ),
        after=Scheme(
            tokens=(
                Tok("Name₁", "H", "sem", "obl", 4, "Moskvas"),
                Tok("Name₂", "H", "gen", "obl", 4, "Spartaki"),
                Tok("vastu", "K", "", "case", 2, "vastu"),
                Tok("Verb", "V", "", "root", 0, "läks"),
            ),
            nes=((1, 1, "LOC"), (2, 2, "LOC")),
        ),
        select=_b2(merge=False),
        fix_nes=_split,
        notes=(
            (
                "Defined by the next word since 23 Nov. The 5 labelled spans that "
                "need merge right although Name₂ is not `nmod` of the next word "
                "(`[[Maardu karjääris]]`, `[[Kallavere teel]]`, `[[Linnamäe teel]]`, "
                "`[[Kentmanni 13]]`, `[[Struve 1]]`) moved to B2a; the old B2a "
                "non-merges (`Balti regiooni`, `UNESCO pärandi`) are now here."
            ),
            (
                "Name₂ is sometimes not a LOC (`[[Teäri]]`, `[[Günesi]]` persons, "
                "`Leeduga [[UNESCO]]` an organisation); type fixes are left out for now."
            ),
            (
                "Split + trim when Name₂ starts something outside the tagset "
                "(`Balti päev`, `Balti kolmikkohtumine`: events)."
            ),
        ),
    ),
    Entry(
        id="B3",
        pattern=PATTERN,
        title="place + common word",
        status="fix",
        where="Name₁ is in a semantic case and the second word is lowercase",
        problem="a lowercase common word after the place name was added to the NE",
        actions=(Action("trim right", "NE", "drop the second word"),),
        before=Scheme(
            tokens=(
                Tok("Verb", "V", "", "root", 0, "õppis"),
                Tok("Name₁", "H", "sem", "obl", 1, "Tartus"),
                Tok("word₂", "any", "any", "amod", 4, "prantsuse"),
                Tok("Noun", "S", "any", "obj", 1, "keelt"),
            ),
            nes=((2, 3, "LOC"),),
            span=(2, 3),
        ),
        after=Scheme(
            tokens=(
                Tok("Verb", "V", "", "root", 0, "õppis"),
                Tok("Name₁", "H", "sem", "obl", 1, "Tartus"),
                Tok("word₂", "any", "any", "amod", 4, "prantsuse"),
                Tok("Noun", "S", "any", "obj", 1, "keelt"),
            ),
            nes=((2, 2, "LOC"),),
        ),
        select=_group("B3_common_word"),
        fix_nes=_trim_right,
        notes=(
            (
                "442 spans end in `külla/külas` (idiom `X-le külla` 'to visit X'); there "
                "Name₁ is often a person (`Arvile külla`); its type is left as is."
            ),
        ),
    ),
    Entry(
        id="C1",
        pattern=PATTERN,
        title="coordinated names sharing GEO",
        status="exception",
        where="the second word is a generic place noun (GEO) and Name₁ is `conj` "
        "to an outside word",
        problem="none: in `Viljandi ja Valga maakonnast` the shared GEO noun makes "
        "the second NE two roots; UD attaches Name₁ to the first conjunct",
        actions=(),
        before=Scheme(
            tokens=(
                Tok("Name₀", "H", "gen", "nmod", 4, "Viljandi"),
                Tok("ja", "J", "", "cc", 3, "ja"),
                Tok("Name₁", "H", "gen", "conj", 1, "Valga"),
                Tok("GEO", "S", "any", "obl", 5, "maakonnast"),
                Tok("Verb", "A", "", "acl", 0, "pärineva"),
            ),
            nes=((3, 4, "LOC"),),
            span=(3, 4),
        ),
        after=Scheme(
            tokens=(
                Tok("Name₀", "H", "gen", "nmod", 4, "Viljandi"),
                Tok("ja", "J", "", "cc", 3, "ja"),
                Tok("Name₁", "H", "gen", "conj", 1, "Valga"),
                Tok("GEO", "S", "any", "obl", 5, "maakonnast"),
                Tok("Verb", "A", "", "acl", 0, "pärineva"),
            ),
            nes=((3, 4, "LOC"),),
        ),
        select=_group("C1_generic_coord"),
        notes=(
            (
                "Known exceptions: `Euroopa Liidu` (an organisation); plural GEO "
                "(`Harjumaa valdade`) is not part of a name."
            ),
            (
                "The expert: coordination is two LOCs; whether Name₀ should also get "
                "GEO is a guideline question (rule 4)."
            ),
        ),
    ),
    Entry(
        id="C2",
        pattern=PATTERN,
        title="name + GEO, Name₁ attached elsewhere",
        status="fix",
        where="the second word is a generic place noun (GEO) and Name₁ attaches "
        "to an outside word in any other way (`nmod`, `appos`, `nsubj`, `flat`…)",
        problem="the NE is mostly right; the parser attached Name₁ outside, "
        "although it modifies GEO",
        actions=(
            Action(
                "re-attach Name₁ as nmod of GEO", "syntax", "head → GEO, deprel `nmod`"
            ),
        ),
        before=Scheme(
            tokens=(
                Tok("Noun", "S", "gen", "nmod", 3, "oblasti"),
                Tok("Name₁", "H", "gen", "appos", 1, "Sovetski"),
                Tok("GEO", "S", "any", "obl", 4, "linna"),
                Tok("Verb", "V", "", "root", 0, "hakatakse"),
            ),
            nes=((2, 3, "LOC"),),
            span=(2, 3),
        ),
        after=Scheme(
            tokens=(
                Tok("Noun", "S", "gen", "nmod", 3, "oblasti"),
                Tok("Name₁", "H", "gen", "nmod", 3, "Sovetski"),
                Tok("GEO", "S", "any", "obl", 4, "linna"),
                Tok("Verb", "V", "", "root", 0, "hakatakse"),
            ),
            nes=((2, 3, "LOC"),),
            changed=frozenset({2}),
        ),
        select=_group("C2_generic_other"),
        notes=(
            (
                "Same syntax fix as A2. Exceptions: `Põhja-Iraagi linna`, "
                "`Lemminkäinen linnale`."
            ),
            (
                "The re-attachment is not checked: no arc labels yet. In A2 the same "
                "action was right for only 13 of 20 arcs, so `fix` here is provisional."
            ),
        ),
    ),
    Entry(
        id="D0",
        pattern=PATTERN,
        title="text usually one tree",
        status="flag",
        where="both words capitalised, second not GEO; the same text is one tree in "
        "most of its ≥ 20 occurrences (`Saudi Araabia`)",
        problem="mixed: some are fine names parsed apart here, some are other types "
        "(sports clubs `Viimsi Cartini`)",
        actions=(Action("flag for review", "NE", "no generic fix"),),
        before=Scheme(
            tokens=(
                Tok("Name₁", "H", "gen", "nmod", 3, "Viimsi"),
                Tok("Name₂", "H", "gen", "nmod", 3, "Cartini"),
                Tok("Noun", "S", "any", "obl", 0, "algusega"),
            ),
            nes=((1, 2, "LOC"),),
            span=(1, 2),
        ),
        after=Scheme(
            tokens=(
                Tok("Name₁", "H", "gen", "nmod", 3, "Viimsi"),
                Tok("Name₂", "H", "gen", "nmod", 3, "Cartini"),
                Tok("Noun", "S", "any", "obl", 0, "algusega"),
            ),
            nes=((1, 2, "LOC"),),
        ),
        select=_group("D0_usually_one_tree"),
        notes=("No boundary change; type fixes are left out for now.",),
    ),
    Entry(
        id="D1",
        pattern=PATTERN,
        title="both names modify the next noun",
        status="flag",
        where="both words capitalised, second not GEO; Name₂ is a modifier of a "
        "lowercase noun right after the span",
        problem="either two places (`USA Virginia rannikust`) or the start of an "
        "organisation name (`[[Eesti Moskva saatkonna]]`)",
        actions=(
            Action("split", "NE", "if Noun is not an organisation word"),
            Action("merge right", "NE", "if Noun is one (`saatkond`, `kool`)"),
        ),
        before=Scheme(
            tokens=(
                Tok("Name₁", "H/Y", "gen", "nmod", 3, "USA"),
                Tok("Name₂", "H", "gen", "nmod", 3, "Virginia"),
                Tok("Noun", "S", "any", "obl", 0, "rannikust"),
            ),
            nes=((1, 2, "LOC"),),
            span=(1, 2),
        ),
        after=Scheme(
            tokens=(
                Tok("Name₁", "H/Y", "gen", "nmod", 3, "USA"),
                Tok("Name₂", "H", "gen", "nmod", 3, "Virginia"),
                Tok("Noun", "S", "any", "obl", 0, "rannikust"),
            ),
            nes=((1, 1, "LOC"), (2, 2, "LOC")),
        ),
        select=_group("D1_w2_modifies_next"),
        notes=(
            (
                "The choice between the two fixes needs an organisation-word list; the "
                "after scheme shows the split."
            ),
        ),
    ),
    Entry(
        id="D2",
        pattern=PATTERN,
        title="two names in different roles",
        status="fix",
        where="both words capitalised, second not GEO, not D0 or D1",
        problem="two names with separate roles in the clause (`USA` nsubj, "
        "`Jugoslaavia` obj) were tagged as one",
        actions=(SPLIT,),
        before=Scheme(
            tokens=(
                Tok("Verb", "V", "", "root", 0, "alistas"),
                Tok("Name₁", "H/Y", "nom", "nsubj", 1, "USA"),
                Tok("Name₂", "H", "any", "obj", 1, "Jugoslaavia"),
            ),
            nes=((2, 3, "LOC"),),
            span=(2, 3),
        ),
        after=Scheme(
            tokens=(
                Tok("Verb", "V", "", "root", 0, "alistas"),
                Tok("Name₁", "H/Y", "nom", "nsubj", 1, "USA"),
                Tok("Name₂", "H", "any", "obj", 1, "Jugoslaavia"),
            ),
            nes=((2, 2, "LOC"), (3, 3, "LOC")),
        ),
        select=_group("D2_two_proper"),
        fix_nes=_split,
    ),
    Entry(
        id="E",
        pattern=PATTERN,
        title="other",
        status="flag",
        where="everything else: the second word is a number, punctuation or "
        "lowercase non-GEO word after a name not in a semantic case",
        problem="mostly a non-name word added to the NE (`USA 1983`, `USA /`); "
        "sometimes the start of an organisation (`Narva saksa kooli`)",
        actions=(
            Action("trim right", "NE", "when the second word is a number or symbol"),
        ),
        before=Scheme(
            tokens=(
                Tok("Noun", "S", "any", "root", 0, "The"),
                Tok("Name₁", "Y", "-", "conj", 1, "USA"),
                Tok("Number", "N", "-", "parataxis", 1, "1983"),
            ),
            nes=((2, 3, "LOC"),),
            span=(2, 3),
        ),
        after=Scheme(
            tokens=(
                Tok("Noun", "S", "any", "root", 0, "The"),
                Tok("Name₁", "Y", "-", "conj", 1, "USA"),
                Tok("Number", "N", "-", "parataxis", 1, "1983"),
            ),
            nes=((2, 2, "LOC"),),
        ),
        select=_group("E_other"),
    ),
)
