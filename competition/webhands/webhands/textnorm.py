"""Normalize model-written text: plain punctuation and spaces, no invisible or exotic characters."""

from __future__ import annotations

import re
import unicodedata

_MAP = {
    "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": " - ", "―": "-", "−": "-",
    "‘": "'", "’": "'", "‚": "'", "‛": "'", "′": "'",
    "“": '"', "”": '"', "„": '"', "″": '"',
    "…": "...", " ": " ", " ": " ", " ": " ", " ": " ", " ": " ", " ": " ",
    " ": " ", "​": "", "‌": "", "‍": "", "﻿": "", "­": "",
}
_TABLE = str.maketrans(_MAP)
_SPACES = re.compile(r"[ \t]{2,}")


def norm(text: str) -> str:
    """NFKC-normalize, map typographic punctuation to ASCII, collapse runs of spaces (newlines kept)."""
    if not text:
        return text
    t = unicodedata.normalize("NFKC", text).translate(_TABLE)
    t = "".join(ch for ch in t if ch in "\n\t" or unicodedata.category(ch)[0] != "C")
    lines = [_SPACES.sub(" ", ln).strip() for ln in t.split("\n")]
    return "\n".join(lines).strip()


def norm_obj(obj):
    """Recursively normalize every string in a JSON-like object."""
    if isinstance(obj, str):
        return norm(obj)
    if isinstance(obj, list):
        return [norm_obj(x) for x in obj]
    if isinstance(obj, dict):
        return {k: norm_obj(v) for k, v in obj.items()}
    return obj
