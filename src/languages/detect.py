"""Language detection and adapter selection.

A script heuristic, no extra dependency: the language is decided by the alphabet of the letters.

* Cyrillic letters outnumber Latin letters -> Russian, unless the text uses letters specific to
  Kazakh (ә ғ қ ң ө ұ ү һ і) or Ukrainian (ї є ґ), which the project does not support: that is
  reported as an error, because Kazakh is only a zero-shot experiment and has no adapter.
* Latin letters dominate -> English. Limitation: other Latin-script languages (French, German,
  ...) cannot be told apart from English by script and are treated as English.
* Anything else (no letters, Chinese, Arabic, ...) -> ``UnsupportedLanguageError``.
"""
from __future__ import annotations

import re

SUPPORTED = ("en", "ru")
_CYRILLIC = re.compile(r"[а-яёА-ЯЁ]")
_LATIN = re.compile(r"[A-Za-z]")
_OTHER_CYRILLIC = re.compile(r"[әғқңөұүһіӘҒҚҢӨҰҮҺІїєґЇЄҐ]")
_ANY_LETTER = re.compile(r"[^\W\d_]")


class UnsupportedLanguageError(ValueError):
    """The text is in a language (or script) that no adapter supports."""


def detect_language(text: str) -> str:
    """'en' or 'ru'; raises UnsupportedLanguageError for anything else."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    supported = ", ".join(SUPPORTED)
    if not _ANY_LETTER.search(text):
        raise UnsupportedLanguageError(
            f"cannot detect the language: the text has no letters. Supported languages: {supported}")
    cyr = len(_CYRILLIC.findall(text)) + len(_OTHER_CYRILLIC.findall(text))
    lat = len(_LATIN.findall(text))
    if cyr == 0 and lat == 0:
        raise UnsupportedLanguageError(
            f"unsupported language or script. Supported languages: {supported}")
    if cyr > lat:
        if _OTHER_CYRILLIC.search(text):
            raise UnsupportedLanguageError(
                "the text looks like Kazakh or another non-Russian Cyrillic language, which is not "
                f"supported (Kazakh is a zero-shot experiment only). Supported languages: {supported}")
        return "ru"
    return "en"
