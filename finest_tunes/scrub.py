"""Replace personal identifiers in text with placeholders, and count what was replaced.

Kinds, in the order they are applied (a URL is taken whole before the email or handle inside it):
URLs, emails, card-like numbers (13 to 19 digits that pass the Luhn check), phone-like numbers
(9 to 19 digits with separators), and @handles. The manifest holds counts per kind and never any text.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

PLACEHOLDERS = {
    "url": "<URL>",
    "email": "<EMAIL>",
    "card": "<CARD>",
    "phone": "<PHONE>",
    "handle": "<HANDLE>",
}

_URL = re.compile(r"(?:https?://|www\.|t\.me/)[^\s<>\"']+")
_EMAIL = re.compile(r"(?<![A-Za-z0-9._%+-])[\w.%+-]+@(?:[^\W_][\w-]*\.)+[^\W\d_]{2,}")
_DIGIT_RUN = re.compile(r"(?<![A-Za-z0-9_+])(?:\+|\()?\d+(?:[ ().\u00a0\u2010-\u2015-]{0,2}\d+)*(?![A-Za-z0-9_])")
_HANDLE = re.compile(r"(?<![A-Za-z0-9_@])@[A-Za-z][A-Za-z0-9_]{3,31}\b")


@dataclass(frozen=True)
class Scrubbed:
    text: str
    counts: Counter


def _luhn(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _is_decimal_or_list(raw: str) -> bool:
    """Numbers that are ordinary text, not phone numbers: a decimal such as `3.14159265358979` (one digit,
    a dot, then the fraction), and a numbered list such as `1. 2. ... 10.` (a dot then a space, with every
    group one or two digits)."""
    groups = re.findall(r"\d+", raw)
    if re.search(r"\.\s", raw) and all(len(g) <= 2 for g in groups):
        return True  # a list of short numbers; a phone has longer groups even if written `555. 010`
    return re.fullmatch(r"[+(]?\d\.\d+", raw) is not None


def _digit_run(match: re.Match, counts: Counter) -> str:
    raw = match.group(0)
    digits = re.sub(r"\D", "", raw)
    if 13 <= len(digits) <= 19 and _luhn(digits):
        counts["card"] += 1
        return PLACEHOLDERS["card"]
    if 9 <= len(digits) <= 19 and not _is_decimal_or_list(raw):
        counts["phone"] += 1
        return PLACEHOLDERS["phone"]
    return raw


def scrub(text: str) -> Scrubbed:
    """Return the text with identifiers replaced, and how many of each kind were replaced."""
    counts: Counter = Counter()

    def _sub(pattern: re.Pattern, kind: str, s: str) -> str:
        def repl(_m: re.Match) -> str:
            counts[kind] += 1
            return PLACEHOLDERS[kind]

        return pattern.sub(repl, s)

    out = _sub(_URL, "url", text)
    out = _sub(_EMAIL, "email", out)
    out = _DIGIT_RUN.sub(lambda m: _digit_run(m, counts), out)
    out = _sub(_HANDLE, "handle", out)
    return Scrubbed(text=out, counts=counts)


def manifest(counts: Counter) -> dict[str, int]:
    """Counts per kind, with every kind present (zero when absent). Contains no text."""
    return {kind: int(counts.get(kind, 0)) for kind in PLACEHOLDERS}
