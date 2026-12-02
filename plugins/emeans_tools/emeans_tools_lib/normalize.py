"""Text normalisation and the exact-duplicate pre-pass (runs before any embedding)."""

from __future__ import annotations

import hashlib
import re
import unicodedata

_WS = re.compile(r"\s+")


def normalise_text(s: str) -> str:
    """NFC, casefold, collapse every Unicode whitespace run to one space, strip."""
    return _WS.sub(" ", unicodedata.normalize("NFC", s).casefold()).strip()


def exact_prepass(texts: list[str]) -> tuple[list[int], dict[int, int], list[int]]:
    """Split texts into (unique indices, {dropped: kept} exact duplicates, blank indices).

    Blank texts (nothing left after normalisation) are neither unique nor dropped. The first
    occurrence of a normalised text is the one that is kept.
    """
    seen: dict[bytes, int] = {}
    unique: list[int] = []
    dropped: dict[int, int] = {}
    blanks: list[int] = []
    for i, text in enumerate(texts):
        norm = normalise_text(text)
        if not norm:
            blanks.append(i)
            continue
        key = hashlib.sha256(norm.encode("utf-8")).digest()
        first = seen.get(key)
        if first is None:
            seen[key] = i
            unique.append(i)
        else:
            dropped[i] = first
    return unique, dropped, blanks
