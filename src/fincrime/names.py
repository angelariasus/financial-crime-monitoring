"""Name normalisation for sanctions screening: one canonical form for list names and queries.

``parse_name`` turns a raw name into the parts the matcher compares:

1. Unicode NFKD and removal of the combining marks (``José`` -> ``Jose``), then ``anyascii`` for
   letters NFKD does not decompose and for other scripts (``Łódź`` -> ``Lodz``, Cyrillic,
   Arabic, Chinese -> a Latin romanisation).
2. Case folding; dotted abbreviations joined (``S.A.`` -> ``sa``, ``L.L.C.`` -> ``llc``);
   apostrophes dropped (``O'Neil`` -> ``oneil``); ``&`` read as ``and``; every other
   punctuation mark a separator.
3. Honorifics (``Mr``, ``Dr``, ...) removed; for organisations, legal forms (``LLC``, ``Ltd``,
   ``S.A.``, ``OOO``, ``joint stock company``, ...) removed and kept apart as a canonical class,
   and connecting words (``of``, ``the``, ``and``) removed.

Each remaining token also gets phonetic keys: its Double Metaphone codes and a transliteration
skeleton (``skeleton``) that merges common romanisation variants (``Mohammed``/``Muhammad``,
``Youssef``/``Yusuf``, ``Ivanov``/``Ivanoff``). Token order is kept (``tokens``) and also
removed (``sorted_key``), so that both order-sensitive and order-free comparisons are possible.
"""

import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache

from anyascii import anyascii
from doublemetaphone import doublemetaphone

PERSON = "individual"
ORGANIZATION = "entity"
VESSEL = "vessel"
AIRCRAFT = "aircraft"
KINDS = (PERSON, ORGANIZATION, VESSEL, AIRCRAFT)

_HONORIFICS = "mr mrs ms miss mx dr prof sir dame lord lady rev hon mme mlle herr frau sr sra srta"
HONORIFICS = frozenset(_HONORIFICS.split())
# Connecting words, removed from organisation names only (in person names they are particles).
_CONNECTORS = (
    "of the and und et for de del della des du da do dos la le les der die van von ve y e i"
)
CONNECTORS = frozenset(_CONNECTORS.split())

# Legal forms, as normalised token sequences, with the class they belong to. Longer phrases are
# matched first. Forms that are also common words or name particles in some language (``as``,
# ``ab``, ``ag``, ``co``, ``sa``) are removed only from organisation names.
_LEGAL_FORMS: dict[str, tuple[str, ...]] = {
    "limited_liability": (
        "limited liability company",
        "limited liability partnership",
        "obshchestvo s ogranichennoi otvetstvennostiu",
        "obshchestvo s ogranichennoy otvetstvennostyu",
        "obshchestvo s ogranichennoi otvetstvennostyu",
        "tovarishchestvo s ogranichennoi otvetstvennostiu",
        "sociedad de produccion rural de responsabilidad ilimitada",
        "sociedad de responsabilidad limitada de capital variable",
        "sociedad de responsabilidad limitada",
        "s de rl de cv",
        "spr de ri",
        "s de rl",
        "sp z o o",
        "spolka z ograniczona odpowiedzialnoscia",
        "llc",
        "llp",
        "ooo",
        "too",
        "ltda",
        "gmbh",
        "sarl",
        "srl",
        "sro",
        "bv",
        "bvba",
        "kft",
        "doo",
        "tov",
        "fz llc",
        "fzllc",
        "fze",
        "fzco",
        "fzc",
    ),
    "joint_stock": (
        "public joint stock company",
        "closed joint stock company",
        "open joint stock company",
        "joint stock company",
        "publichnoe aktsionernoe obshchestvo",
        "zakrytoe aktsionernoe obshchestvo",
        "otkrytoe aktsionernoe obshchestvo",
        "aktsionernoe obshchestvo",
        "sociedad anonima de capital variable",
        "sociedad anonima",
        "societe anonyme",
        "anonim sirketi",
        "sapi de cv",
        "sa de cv",
        "aktsionernoe obshestvo",
        "pjsc",
        "ojsc",
        "cjsc",
        "jsc",
        "pao",
        "oao",
        "zao",
        "ao",
        "sa",
        "sas",
        "spa",
        "nv",
        "ag",
        "as",
        "asa",
        "ab",
        "oy",
        "oyj",
        "aps",
        "plc",
        "tbk",
        "sl",
        "sae",
        "sal",
    ),
    "limited": (
        "private limited company",
        "private limited",
        "pvt ltd",
        "pte ltd",
        "co ltd",
        "company limited",
        "ltd sti",
        "limited sirketi",
        "sdn bhd",
        "limited",
        "ltd",
        "pvt",
        "pte",
        "bhd",
        "pty",
        "sti",
    ),
    "corporation": (
        "incorporated",
        "corporation",
        "inc",
        "corp",
        "kk",
        "kabushiki kaisha",
    ),
    "company": ("company", "co", "kompaniya", "sherkat", "sirketi", "compania", "cia", "cie"),
    "partnership": ("limited partnership", "lp", "kg", "gbr", "snc"),
}
LEGAL_FORMS: tuple[tuple[tuple[str, ...], str], ...] = tuple(
    sorted(
        (
            (tuple(phrase.split()), form)
            for form, phrases in _LEGAL_FORMS.items()
            for phrase in phrases
        ),
        key=lambda item: -len(item[0]),
    )
)
# Forms removed whatever the kind of the name: none of them is a common word or particle.
UNAMBIGUOUS_FORMS = frozenset(
    phrase
    for phrase, _ in LEGAL_FORMS
    if len(phrase) > 1 or phrase[0] not in {"as", "ab", "ag", "ao", "co", "sa", "sl", "kk", "kg"}
)

_DOTTED = re.compile(r"\b[a-z](?:\.[a-z])+\b\.?")
# Apostrophes: ASCII, grave, left and right single quotation marks, modifier apostrophe, acute.
_APOSTROPHES = re.compile("['`" + "".join(map(chr, (0x2018, 0x2019, 0x02BC, 0x00B4))) + "]")
_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def to_ascii(text: str) -> str:
    """NFKD with combining marks removed, then ``anyascii`` for whatever is not ASCII yet."""
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(c for c in decomposed if not unicodedata.combining(c))
    return stripped if stripped.isascii() else anyascii(stripped)


def normalise_text(text: str) -> str:
    """Lower-case ASCII words separated by single spaces (steps 1 and 2 of the module doc)."""
    # Apostrophes go first: NFKD would turn an acute accent used as one into a space.
    text = to_ascii(_APOSTROPHES.sub("", text or "")).casefold()
    text = _DOTTED.sub(lambda m: " " + m.group(0).replace(".", "") + " ", text)
    text = text.replace("&", " and ")
    return _NON_ALNUM.sub(" ", text).strip()


def _strip_legal_forms(tokens: list[str], organisation: bool) -> tuple[list[str], str | None]:
    kept: list[str] = []
    form: str | None = None
    i = 0
    while i < len(tokens):
        for phrase, name in LEGAL_FORMS:
            end = i + len(phrase)
            if tuple(tokens[i:end]) == phrase and (organisation or phrase in UNAMBIGUOUS_FORMS):
                form = form or name
                i = end
                break
        else:
            kept.append(tokens[i])
            i += 1
    return kept, form


@lru_cache(maxsize=200_000)
def phonetic_codes(token: str) -> tuple[str, ...]:
    """The token's Double Metaphone codes (one or two); digits are kept as they are."""
    if not token.isalpha():
        return (token,)
    codes = tuple(dict.fromkeys(c for c in doublemetaphone(token) if c))
    return codes or (token,)


# Romanisation variants merged by the skeleton, applied in this order.
_SKELETON_RULES = (
    ("dzh", "j"),
    ("zh", "j"),
    ("tch", "ch"),
    ("sch", "sh"),
    ("kh", "h"),
    ("gh", "g"),
    ("ph", "f"),
    ("ck", "k"),
    ("q", "k"),
    ("w", "v"),
    ("ou", "u"),
    ("oo", "u"),
    ("ee", "i"),
    ("y", "i"),
    ("x", "ks"),
)
_VOWELS = re.compile(r"[aeiou]")
_REPEATS = re.compile(r"(.)\1+")


@lru_cache(maxsize=200_000)
def skeleton(token: str) -> str:
    """A transliteration key: variant spellings merged, repeated letters collapsed, vowels after
    the first letter dropped (``mohammed``, ``muhammad``, ``mohamad`` -> ``mhmd``)."""
    if not token.isalpha() or len(token) < 3:
        return token
    key = token
    for old, new in _SKELETON_RULES:
        key = key.replace(old, new)
    if key.startswith("j"):
        key = "i" + key[1:]
    key = re.sub(r"(o|e)ff$", r"\1v", key)
    key = _REPEATS.sub(r"\1", key)
    return key[0] + _VOWELS.sub("", key[1:])


@dataclass(frozen=True)
class ParsedName:
    """A name in the form the matcher compares."""

    raw: str
    tokens: tuple[str, ...]
    legal_form: str | None

    @property
    def text(self) -> str:
        return " ".join(self.tokens)

    @property
    def sorted_key(self) -> str:
        return " ".join(sorted(self.tokens))

    @property
    def compact(self) -> str:
        return "".join(self.tokens)

    @property
    def phonetic(self) -> tuple[tuple[str, ...], ...]:
        return tuple(phonetic_codes(t) for t in self.tokens)

    @property
    def skeletons(self) -> tuple[str, ...]:
        return tuple(skeleton(t) for t in self.tokens)


def parse_name(raw: str, kind: str | None = None) -> ParsedName:
    """Normalise ``raw``; ``kind`` is one of ``KINDS`` or None when unknown.

    Legal forms are removed from organisation names; from other names (and when the kind is
    unknown) only the forms that cannot be a word or a particle are. An aircraft's registration
    mark is one token (``EP-ABC`` -> ``epabc``). Honorifics are removed when
    another token remains. A name made only of removable tokens keeps them.
    """
    tokens = normalise_text(raw).split()
    if not tokens:
        return ParsedName(raw, (), None)
    if kind == AIRCRAFT:
        # Registration marks and serial numbers are written with or without separators.
        return ParsedName(raw, ("".join(tokens),), None)
    organisation = kind == ORGANIZATION
    kept, form = (tokens, None) if kind == PERSON else _strip_legal_forms(tokens, organisation)
    if organisation:
        kept = [t for t in kept if t not in CONNECTORS]
    kept = [t for t in kept if t not in HONORIFICS]
    if not kept:
        return ParsedName(raw, tuple(tokens), form)
    return ParsedName(raw, tuple(kept), form)


def deletion_keys(token: str, min_length: int = 4) -> tuple[str, ...]:
    """Every string one deletion away from ``token`` (for tokens of ``min_length`` or more).

    Two tokens within one insertion, deletion, substitution or adjacent transposition of each
    other share at least one of these keys or the token itself (the SymSpell observation).
    """
    if len(token) < min_length:
        return ()
    return tuple(dict.fromkeys(token[:i] + token[i + 1 :] for i in range(len(token))))
