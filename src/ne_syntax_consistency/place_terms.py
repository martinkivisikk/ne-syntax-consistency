"""Place-term lists in data/place_terms/ (one lemma per line), built in notebooks/08_place_terms.

- geo-terms.txt: natural features, the original list (never edited here)
- geo-terms-extra.txt: natural features found in the corpus, not in geo-terms.txt
- admin-terms.txt: administrative and political units (`vald`, `riik`, `oblast`)
- street-terms.txt: streets and roads (`tänav`, `tee`, `mnt`)
- facility-terms.txt: buildings and facilities (`keskus`, `jaam`, `kirik`)

GEO (generic heads of place names, subgroups C1/C2) = natural + admin + street.
MERGE_RIGHT (merge right in B2a) = street + facility; a house number merges too.
"""

import re
from functools import cache
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "data/place_terms"
NATURAL = ("geo-terms.txt", "geo-terms-extra.txt")
ADMIN = ("admin-terms.txt",)
STREET = ("street-terms.txt",)
FACILITY = ("facility-terms.txt",)

# `13`, `1a`, `13/2`, `5-7`, `13A`
_HOUSE_NUMBER = re.compile(r"\d+[a-zA-Z]?([/-]\d+[a-zA-Z]?)?")
# Vabamorf's first analysis of `teel`/`teele`/`teelt` is often the adverb
# (`Kallavere teel`), so its lemma is not `tee`
LEMMA_ALIASES = {"teel": "tee", "teele": "tee", "teelt": "tee"}


def norm_lemma(lemma: str) -> str:
    low = lemma.lower()
    return LEMMA_ALIASES.get(low, low)


def read_terms(path: Path) -> set[str]:
    """Lowercased lemmas of a list file; blank lines and `#` comments skipped."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return {s.strip().lower() for s in lines if s.strip() and not s.startswith("#")}


@cache
def terms(*names: str, data: Path = DATA) -> frozenset[str]:
    """Union of the named list files in `data`."""
    out = set()
    for n in names:
        out |= read_terms(data / n)
    return frozenset(out)


def geo_terms(data: Path = DATA) -> frozenset[str]:
    return terms(*NATURAL, *ADMIN, *STREET, data=data)


def merge_right_terms(data: Path = DATA) -> frozenset[str]:
    return terms(*STREET, *FACILITY, data=data)


def is_house_number(word: str) -> bool:
    return bool(_HOUSE_NUMBER.fullmatch(word))
