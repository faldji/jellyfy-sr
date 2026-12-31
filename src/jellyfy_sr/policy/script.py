"""Guess a language from the writing system of a title, for tracks with no other clue."""

from __future__ import annotations

import unicodedata
from functools import lru_cache

# Latin is absent on purpose: it cannot tell French from English.
_SCRIPTS = {
    "THAI": "th",
    "HANGUL": "ko",
    "HIRAGANA": "ja",
    "KATAKANA": "ja",
    "CJK": "zh",
    "CYRILLIC": "ru",
    "ARABIC": "ar",
    "HEBREW": "he",
    "GREEK": "el",
    "DEVANAGARI": "hi",
}
# A lone symbol-like letter is usually styling.
_MIN_LETTERS = 2


@lru_cache(maxsize=65536)
def _from_text(text: str) -> str | None:
    if text.isascii():
        return None
    letters = 0
    found: dict[str, int] = {}
    for char in text:
        if not char.isalpha():
            continue
        letters += 1
        language = _SCRIPTS.get(unicodedata.name(char, "").split(" ")[0])
        if language:
            found[language] = found.get(language, 0) + 1
    # Kana settles that the Chinese characters around it are Japanese.
    if "ja" in found:
        found["ja"] += found.pop("zh", 0)
    if not found:
        return None
    best = max(found, key=found.__getitem__)
    return best if found[best] >= _MIN_LETTERS and found[best] * 2 > letters else None


def script_language(title: str, artist: str = "") -> str | None:
    return _from_text(title) or _from_text(artist)
