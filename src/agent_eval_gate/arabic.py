"""Arabic text normalisation used by agents and scorers.

Arabic user input varies in ways that break naive matching: alef forms,
taa marbuta vs haa, alef maqsura vs yaa, diacritics, tatweel (elongation)
and Arabic-Indic digits. Normalising both sides before comparison removes
that noise without changing meaning.
"""

from __future__ import annotations

import re

_DIACRITICS = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭ]")
_TATWEEL = "ـ"
_ALEF = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا"})
_LETTERS = str.maketrans({"ة": "ه", "ى": "ي", "ؤ": "و", "ئ": "ي"})
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_ARABIC_CHAR = re.compile(r"[؀-ۿ]")


def normalize(text: str) -> str:
    """Return a lower-cased, Arabic-normalised copy of ``text``."""
    text = _DIACRITICS.sub("", text).replace(_TATWEEL, "")
    text = text.translate(_ALEF).translate(_LETTERS).translate(_DIGITS)
    text = re.sub(r"(.)\1{2,}", r"\1", text)  # collapse elongation: "كتيييير" -> "كتير"
    return re.sub(r"\s+", " ", text).strip().lower()


def is_arabic(text: str, threshold: float = 0.3) -> bool:
    """True when at least ``threshold`` of the letters are Arabic script."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return False
    arabic = sum(1 for c in letters if _ARABIC_CHAR.match(c))
    return arabic / len(letters) >= threshold


def extract_number(text: str) -> int | None:
    """First integer in ``text`` after digit normalisation."""
    match = re.search(r"\d+", normalize(text))
    return int(match.group()) if match else None
