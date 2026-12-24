"""Sorunun dilini (Türkçe / İngilizce) LLM çağırmadan belirler; cevap dili bununla açıkça istenir."""

from __future__ import annotations

import re
from typing import Literal

Language = Literal["tr", "en"]

_TURKISH_WORDS = frozenset(
    "ve veya bir bu şu ile için mi mı mu mü ne nedir neden nasıl nerede hangi hangisi kaç kaçtır kim "
    "olan olarak göre gibi kadar daha en her ise da de nelerdir midir mıdır arasında arasındaki".split()
)
_ENGLISH_WORDS = frozenset(
    "the a an of and or is are was were do does did what which who why how when where in on to for from "
    "with by than that this it its be between much many".split()
)


def detect_language(text: str) -> Language | None:
    """İşlev sözcüklerini sayar; eşitlikte Türkçe harflere bakar. Karar verilemezse `None` döner."""
    words = re.findall(r"[^\W\d_]+", text)
    if not text.isupper():  # "EN-DE" gibi kısaltmalar Türkçe "en" ve "de" değildir
        words = [w for w in words if len(w) == 1 or not w.isupper()]
    words = [w.replace("İ", "i").lower() for w in words]
    turkish = sum(w in _TURKISH_WORDS for w in words)
    english = sum(w in _ENGLISH_WORDS for w in words)
    if turkish != english:
        return "tr" if turkish > english else "en"
    return "tr" if re.search(r"[çğışöüÇĞİŞÖÜ]", text) else None
