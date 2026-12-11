"""Map aligner output tokens back onto our lyric words (robust to dropped/merged tokens)."""

from __future__ import annotations

import difflib
import re

_MELISMA_VOWEL_EXT_RE = re.compile(r"([a-zA-Z]+)(?:-[aeiouyAEIOUY]{1,2})+\b")
_TWO_VOWEL_MELISMA_RE = re.compile(r"\b([aeiouyAEIOUY][a-zA-Z]{0,2})-\1\b", re.IGNORECASE)
_NONLEXICAL_ROOTS = frozenset(
    {
        "oh",
        "ohh",
        "ohhh",
        "ooh",
        "oooh",
        "ah",
        "ahh",
        "hm",
        "hmm",
        "hmmm",
        "mm",
        "mmm",
        "uh",
        "uhh",
        "mah",
        "la",
        "da",
        "na",
        "ba",
        "sha",
        "woah",
        "whoa",
    }
)


def is_nonlexical_word(word: str) -> bool:
    """True for wordless vocalizations/hums (`Ohh,`, `hm`, `mah-mah-mah-mah`, `dadada`, `la-la`)."""
    parts = ["".join(ch for ch in p.lower() if ch.isalpha()) for p in word.split("-")]
    parts = [p for p in parts if p]
    if not parts:
        return False
    for p in parts:
        if p in _NONLEXICAL_ROOTS:
            continue
        # Repeated 2-char CV vocables written without hyphens (`dadada`, `lalala`, `nanana`).
        if (
            len(p) >= 4
            and len(p) % 2 == 0
            and p == p[:2] * (len(p) // 2)
            and p[:2] in _NONLEXICAL_ROOTS
        ):
            continue
        return False
    return True


def normalize_melisma_word(word: str) -> str:
    """Collapse single-note melisma extensions (`why-y` -> `why`, `so-o` -> `so`, `oh-oh` -> `oh`)
    while keeping multi-beat rhythmic syllable repeats (`mah-mah-mah-mah`) intact for expansion.
    """
    out = _MELISMA_VOWEL_EXT_RE.sub(r"\1", word)
    return _TWO_VOWEL_MELISMA_RE.sub(r"\1", out)


def expand_rhythmic_word(word: str) -> list[str]:
    """Split multi-beat hyphenated syllable repeats (`mah-mah-mah-mah` -> 4x `mah`, `la-la-la` -> 3x `la`)
    so forced aligners allocate duration across all `N` rhythmic attacks instead of 1 collapsed token.
    """
    normed = normalize_melisma_word(word)
    if "-" not in normed:
        return [normed]
    raw_parts = [p for p in normed.split("-") if any(ch.isalnum() for ch in p)]
    if len(raw_parts) >= 2:
        clean = ["".join(ch for ch in p.lower() if ch.isalpha()) for p in raw_parts]
        # Expand when 3+ rhythmic syllables (`mah-mah-mah-mah`, `oh-oh-oh`) or consonant-onset
        # reduplication (`la-la`, `na-na`, `da-da`).
        if len(raw_parts) >= 3 or (
            len(raw_parts) == 2
            and clean[0]
            and clean[0] == clean[1]
            and clean[0][0] not in "aeiouy"
        ):
            return raw_parts
    return [normed]


def _norm(s: str) -> str:
    s2 = normalize_melisma_word(s)
    return "".join(ch for ch in s2.lower() if ch.isalnum())


def match_words(expected: list[str], got: list[str]) -> list[int | None]:
    """For each expected word, the index of the matching output token (or None)."""
    if len(expected) == len(got):
        return list(range(len(expected)))
    sm = difflib.SequenceMatcher(
        a=[_norm(x) for x in expected], b=[_norm(x) for x in got], autojunk=False
    )
    mapping: list[int | None] = [None] * len(expected)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal" or (tag == "replace" and i2 - i1 == j2 - j1):
            for k in range(i2 - i1):
                mapping[i1 + k] = j1 + k
    return mapping
