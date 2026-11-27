"""Language adapters (see ``base.LanguageAdapter``) and language selection."""
from __future__ import annotations

from src.languages.base import LanguageAdapter
from src.languages.detect import SUPPORTED, UnsupportedLanguageError, detect_language

__all__ = ["LanguageAdapter", "UnsupportedLanguageError", "SUPPORTED", "detect_language",
           "get_adapter", "adapter_for_text"]

_CACHE: dict = {}


def get_adapter(lang: str, use_parser: bool = True) -> LanguageAdapter:
    """The adapter for ``lang`` ('en' or 'ru'). ``use_parser=False`` selects the marker-only
    fallback of the Russian adapter (the English adapter always parses)."""
    if lang not in SUPPORTED:
        raise UnsupportedLanguageError(
            f"no language adapter for {lang!r}. Supported languages: {', '.join(SUPPORTED)}")
    key = (lang, use_parser if lang == "ru" else True)
    if key not in _CACHE:
        if lang == "en":
            from src.languages.english import EnglishAdapter
            _CACHE[key] = EnglishAdapter()
        else:
            from src.languages.russian import RussianAdapter
            _CACHE[key] = RussianAdapter(use_parser=use_parser)
    return _CACHE[key]


def adapter_for_text(text: str, lang: str | None = None, use_parser: bool = True) -> LanguageAdapter:
    """Pick the adapter by explicit ``lang`` or by detecting the language of ``text``."""
    return get_adapter(lang or detect_language(text), use_parser)
