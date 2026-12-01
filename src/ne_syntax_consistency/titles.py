"""Title and role nouns next to a named entity (`professor Kala`, `president Ilves`).

A candidate is the word directly before an NE span (`inside = False`) or the
first word of a span of two or more words (`inside = True`) when it is a common
noun or abbreviation (POS `S`/`Y`). Proper nouns (`H`) are not candidates.

Adjacency is measured against the edge of the span, not against the word with
the arc, because in multi-word names the `appos` may hang on any name word.
The arc between the title and the name is the first one found between the
title and a span word: `title_head` (the name word depends on the title, the UD
EDT convention for `juht Andrus Kuusmann`: `appos`), `name_head` (the title
depends on a name word) or `none`.

`modifiers` are the title's dependents to its left outside the span (`keemia`
in `keemia professor Kala`), kept for looking at the wider phrase.

`catalogue` turns the per-lemma table into the title catalogue by rules, with
no hand review: drop rare lemmas, first names that Vabamorf reads as nouns
(mostly inside the span, or Titlecase in the middle of a sentence) and
abbreviations other than title abbreviations; then a lemma is
`honorific`, `kinship` or `group` from closed lists, checked first; then
`role` if EstNLTK's Estonian WordNet calls it a person (see `is_person`: a
sense under `hing.n.01` or `auaste.n.01`, or `elusolend.n.01` but not an
animal or plant), looked up by its longest final compound part if the whole
lemma is not in WordNet, or `group` if it ends in -lane/-lanna and is not a
person there (soomlane, keskerakondlane; teadlane is a role). Everything else
is dropped with the reason in `drop`. The kept lemmas are written to
data/title_terms/<category>-terms.txt (`write_term_lists`, read back with
`title_terms`).
"""

from collections.abc import Iterator
from pathlib import Path

import pandas as pd

from ne_syntax_consistency.place_terms import terms

TITLE_POS = ("S", "Y")
NAME_CASE = r"[A-ZÕÄÖÜŠŽ][a-zõäöüšž]+"
CATEGORIES = ("role", "kinship", "honorific", "group")


def norm_lemma(lemma: str) -> str:
    """Lowercase, compound and derivation marks removed (UD `hüüd_nimi`)."""
    return lemma.lower().replace("_", "").replace("=", "")


def _arc(sentence: dict, t: int, name: list[int]) -> tuple[str, str, int | None]:
    head, deprel = sentence["head"], sentence["deprel"]
    for j in name:
        if head[j] == t + 1:
            return "title_head", deprel[j], j
    for j in name:
        if head[t] == j + 1:
            return "name_head", deprel[t], j
    return "none", "", None


def _context(words: list[str], t: int, span: list[int], width: int = 3) -> str:
    lo, hi = min(t, span[0]), max(span[-1], t)
    left = words[max(0, lo - width) : lo]
    mid = []
    for i in range(lo, hi + 1):
        w = words[i]
        if i == span[0]:
            w = "[[" + w
        if i == span[-1]:
            w = w + "]]"
        mid.append(w)
    return " ".join(left + mid + words[hi + 1 : hi + 1 + width])


def title_candidates(sentence: dict) -> Iterator[dict]:
    """One row per (NE, title word) pair in a sentence record."""
    words, pos, lemma = sentence["words"], sentence["pos"], sentence["lemma"]
    head, deprel = sentence["head"], sentence["deprel"]
    in_ne = {}
    for k, span in enumerate(sentence["ne_words"]):
        for i in span:
            in_ne[i] = k
    for k, (tag, span) in enumerate(zip(sentence["ne_tag"], sentence["ne_words"])):
        span = sorted(span)
        places = []
        if span[0] > 0:
            places.append((span[0] - 1, False, span))
        if len(span) > 1:
            places.append((span[0], True, span[1:]))
        for t, inside, name in places:
            if pos[t] not in TITLE_POS:
                continue
            arc_dir, arc_deprel, arc_word = _arc(sentence, t, name)
            mods = [j for j in range(t) if head[j] == t + 1 and j not in span]
            yield {
                "text_id": sentence["text_id"],
                "ne_index": k,
                "ne_tag": tag,
                "ne_text": " ".join(words[i] for i in span),
                "ne_len": len(span),
                "title_index": t,
                "title_word": words[t],
                "title_lemma": norm_lemma(lemma[t]),
                "title_pos": pos[t],
                "inside": inside,
                "arc_dir": arc_dir,
                "arc_deprel": arc_deprel,
                "arc_word": None if arc_word is None else words[arc_word],
                "title_deprel": deprel[t],
                "title_head_word": words[head[t] - 1] if head[t] else "ROOT",
                "modifiers": " ".join(
                    f"{norm_lemma(lemma[j])}/{deprel[j]}" for j in mods
                ),
                "modifier_ne": " ".join(
                    sentence["ne_tag"][in_ne[j]] for j in mods if j in in_ne
                ),
                "context": _context(words, t, span),
            }


def _top(values: pd.Series, n: int) -> str:
    counts = values[values != ""].value_counts().head(n)
    return "; ".join(f"{v} ({c})" for v, c in counts.items())


def lemma_table(
    cands: pd.DataFrame, n_examples: int = 3, seed: int = 1
) -> pd.DataFrame:
    """Per title lemma: counts by NE type, share inside the span, arc shares,
    other deprels, frequent modifiers and example contexts."""
    c = cands.assign(
        appos=(cands["arc_dir"] == "title_head") & (cands["arc_deprel"] == "appos"),
        no_arc=cands["arc_dir"] == "none",
        arc=cands["arc_dir"] + ":" + cands["arc_deprel"],
        mod1=cands["modifiers"].str.split(" ").str[-1].fillna(""),
        is_Y=cands["title_pos"] == "Y",
        # Titlecase word not at the sentence start: a first name read as a noun
        name_case=cands["title_word"]
        .str.fullmatch(NAME_CASE)
        .astype(float)
        .where(cands["title_index"] > 0),
    )
    g = c.groupby("title_lemma")
    out = pd.DataFrame(
        {
            "n": g.size(),
            "share_inside": g["inside"].mean(),
            "share_appos": g["appos"].mean(),
            "share_no_arc": g["no_arc"].mean(),
            "share_Y": g["is_Y"].mean(),
            "share_name_case": g["name_case"].mean().fillna(0.0),
        }
    )
    by_type = c.pivot_table(
        index="title_lemma",
        columns="ne_tag",
        values="text_id",
        aggfunc="size",
        fill_value=0,
    )
    for tag in ("PER", "ORG", "LOC"):
        out[f"n_{tag}"] = by_type.get(tag, 0)
    other = c[~c["appos"] & ~c["no_arc"]]
    out["other_arcs"] = other.groupby("title_lemma")["arc"].apply(_top, n=4)
    out["top_modifiers"] = g["mod1"].apply(_top, n=5)
    out["examples"] = g["context"].apply(
        lambda s: " || ".join(s.sample(min(n_examples, len(s)), random_state=seed))
    )
    out = out.fillna({"other_arcs": "", "top_modifiers": ""})
    cols = ["n", "n_PER", "n_ORG", "n_LOC", "share_inside", "share_appos"]
    cols += ["share_no_arc", "share_Y", "share_name_case"]
    cols += ["other_arcs", "top_modifiers", "examples"]
    return out[cols].sort_values("n", ascending=False).reset_index()


# --- filtering the lemma table into a catalogue (no hand review) ------------

PERSON = "hing.n.01"  # EstWN "person"
LIVING = "elusolend.n.01"  # some person nouns reach only this (prints, piloot)
RANK = "auaste.n.01"  # military ranks (kindralmajor) are not under PERSON
ANIMAL, PLANT = "loom.n.01", "taim.n.01"
# a person sense that is not the lemma's first sense (käsi, pomm, rahvas) is
# trusted only if the word is mostly the head of an appos to the name
FIGURATIVE_MIN_APPOS = 0.75

# closed lists
KINSHIP = frozenset(
    [
        "ema",
        "isa",
        "poeg",
        "tütar",
        "vend",
        "õde",
        "vanaema",
        "vanaisa",
        "onu",
        "tädi",
        "nõbu",
        "lapselaps",
        "pojapoeg",
        "pojatütar",
        "tütrepoeg",
        "tütretütar",
        "vennapoeg",
        "vennatütar",
        "õepoeg",
        "õetütar",
        "onupoeg",
        "onutütar",
        "tädipoeg",
        "täditütar",
        "väimees",
        "minia",
        "ämm",
        "äi",
        "abikaasa",
        "kaasa",
        "elukaaslane",
        "lapsevanem",
        "sugulane",
        "papa",
        "mamma",
        "memm",
        "taat",
        "vanavanaema",
        "vanavanaisa",
        "sõsar",
        "lell",
        "poolvend",
        "poolõde",
    ]
)
KINSHIP_PREFIXES = ("kasu", "kaksik", "pisi", "noorem", "vanem", "vana", "pere")
HONORIFICS = frozenset(
    [
        "härra",
        "proua",
        "preili",
        "daam",
        "sir",
        "lord",
        "leedi",
        "madame",
        "monsieur",
        "mister",
        "miss",
        "signor",
        "herr",
        "frau",
        "don",
    ]
)
# title abbreviations; other `Y` lemmas before names are mostly initials
TITLE_ABBREVIATIONS = frozenset(
    [
        "dr",
        "hr",
        "pr",
        "prl",
        "prof",
        "sm",
        "õp",
        "mr",
        "mrs",
        "ms",
        "dj",
        "kpt",
        "ltn",
        "kol",
        "mag",
        "akad",
        "dots",
    ]
)
GROUP_SUFFIXES = ("lane", "lanna")
# nationality nouns without the suffix
GROUP_WORDS = frozenset(
    [
        "tšehh",
        "tšehhitar",
        "britt",
        "juut",
        "serb",
        "horvaat",
        "sloveen",
        "slovakk",
        "bulgaar",
        "rumeen",
        "kasahh",
        "usbekk",
        "tatar",
        "grusiin",
        "armeenlane",
        "mongol",
    ]
)
# ASCII transliterations in the corpus (rezhissöör, mänedzher, tshehh)
SPELLING = (("zh", "ž"), ("sh", "š"))
MIN_SUFFIX = 4  # shortest compound part looked up in WordNet


def last_part(lemma: str) -> str:
    """Part after the last hyphen (`pr-juht` -> `juht`)."""
    return lemma.rsplit("-", 1)[-1]


def wordnet_senses(lemma: str, wn) -> list[set[str]]:
    """Per noun sense, the synset name and all its hypernyms."""
    out = []
    for s in wn[lemma]:
        if ".n." not in s.name:
            continue
        names, stack = {s.name}, [s]
        while stack:
            for h in stack.pop().hypernyms:
                if h.name not in names:
                    names.add(h.name)
                    stack.append(h)
        out.append(names)
    return out


def _variants(word: str) -> list[str]:
    out = [word]
    for old, new in SPELLING:
        out += [w.replace(old, new) for w in out if old in w]
    return out


def lookup(lemma: str, senses) -> tuple[str | None, list[set[str]]]:
    """WordNet senses of the lemma, or of its longest final part found there
    (`julgeolekunõunik` -> `nõunik`), trying š/ž for sh/zh; `senses(lemma)`
    returns the sense closures in WordNet's order."""
    for word in _variants(last_part(lemma)):
        for i in range(len(word) - MIN_SUFFIX + 1):
            if i == 1:  # a one-letter prefix is no compound
                continue
            found = senses(word[i:])
            if found:
                return word[i:], found
    return None, []


def _person_sense(sense: set[str]) -> bool:
    if PERSON in sense or RANK in sense:
        return True
    return LIVING in sense and not ({ANIMAL, PLANT} & sense)


def is_person(found: list[set[str]], share_appos: float = 1.0) -> bool:
    """Some sense is a person, the first sense is not an animal, and a person
    sense that is not the first is backed by `share_appos`."""
    if not found or ANIMAL in found[0]:
        return False
    if _person_sense(found[0]):
        return True
    return any(map(_person_sense, found[1:])) and share_appos >= FIGURATIVE_MIN_APPOS


def is_kinship(lemma: str) -> bool:
    word = last_part(lemma)
    if word in KINSHIP:
        return True
    return any(
        word.startswith(p) and word[len(p) :] in KINSHIP for p in KINSHIP_PREFIXES
    )


def categorise(row, senses) -> tuple[str, str, str]:
    """(category, drop reason, WordNet lemma used) for one lemma-table row with
    `title_lemma`, `share_inside`, `share_name_case`, `share_Y`, `share_appos`.
    The closed lists come first, so title abbreviations inside the span
    (`[[hr Kask]]`) are kept."""
    lemma = row["title_lemma"]
    if row["share_Y"] >= 0.5:
        if lemma in TITLE_ABBREVIATIONS:
            return "honorific", "", ""
        return "", "abbreviation", ""
    if lemma in HONORIFICS:
        return "honorific", "", ""
    if is_kinship(lemma):
        return "kinship", "", ""
    if lemma in GROUP_WORDS:
        return "group", "", ""
    if row["share_inside"] >= 0.5:
        return "", "inside_span", ""
    if row["share_name_case"] >= 0.5:
        return "", "name_case", ""
    wn_lemma, found = lookup(lemma, senses)
    person = is_person(found, row["share_appos"])
    if last_part(lemma).endswith(GROUP_SUFFIXES) and not person:
        return "group", "", wn_lemma or ""
    if not found:
        return "", "not_in_wordnet", ""
    if not person:
        return "", "not_person", wn_lemma
    return "role", "", wn_lemma


def catalogue(table: pd.DataFrame, senses, min_n: int = 20) -> pd.DataFrame:
    """The lemma table with `category`, `drop` and `wn_lemma`; rows below
    `min_n` get drop = `rare`."""
    rows = []
    for _, r in table.iterrows():
        if r["n"] < min_n:
            rows.append(("", "rare", ""))
        else:
            rows.append(categorise(r, senses))
    cat = pd.DataFrame(
        rows, columns=["category", "drop", "wn_lemma"], index=table.index
    )
    return pd.concat([table, cat], axis=1)


# --- term lists in data/title_terms/ (one lemma per line, like place_terms) --

TERMS_DIR = Path(__file__).resolve().parents[2] / "data/title_terms"


def term_file(category: str) -> str:
    return f"{category}-terms.txt"


def write_term_lists(kept: pd.DataFrame, out: Path = TERMS_DIR) -> dict[str, int]:
    """One sorted file per category from the catalogue rows; returns sizes."""
    out.mkdir(parents=True, exist_ok=True)
    sizes = {}
    for category in CATEGORIES:
        lemmas = sorted(kept.loc[kept["category"] == category, "title_lemma"])
        (out / term_file(category)).write_text(
            "".join(f"{lemma}\n" for lemma in lemmas), encoding="utf-8"
        )
        sizes[category] = len(lemmas)
    return sizes


def title_terms(*categories: str, data: Path = TERMS_DIR) -> frozenset[str]:
    """Union of the named categories' lists (all four if none named)."""
    return terms(*(term_file(c) for c in categories or CATEGORIES), data=data)
