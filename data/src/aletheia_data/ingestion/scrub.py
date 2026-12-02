"""PII scrub of free text (NFR-PRIV-03): e-mail addresses and phone numbers become ``[removed]``.

The scrub runs on every free-text field (complaint narrative; recall defect, consequence and remedy)
**before** the record body text and the content hash are built, so the stored text, the chunks and the
embeddings never contain what was removed, and the hash is the hash of the scrubbed text (so a rerun gives
the same hash). The number of replacements goes into the ingestion report
(``ingestion_runs.pii_replacements``).

API
---
* :func:`scrub_text` -- stateless ``text -> text`` (the hook signature, :data:`Scrubber`).
* :func:`scrub_text_counting` -- stateless ``text -> (text, replacements)``.
* :class:`PiiScrubber` -- a :data:`Scrubber` that also keeps the running total in ``.replacements``. It is
  **not thread-safe** (one plain integer counter); use one instance per ingestion run (the record builder
  creates one by default).

All three are deterministic and **idempotent**: scrubbing already scrubbed text changes nothing and counts 0
(the replacement contains no digit and no ``@``, so no rule can match it or form a new match around it).

What is replaced (rules, in this order)
---------------------------------------
Each replaced span counts once. A trailing extension (``ext. 123``, ``x45``) belongs to the span.

1. **E-mail addresses** -- ``local@domain.tld`` with a dotted domain and a letters-only top-level domain of
   two or more characters. A bare ``@`` is *not* an e-mail: complaints are full of ``@ 45,000 miles``,
   ``@ 3pm`` and ``2 @ $19.99``, and NHTSA's own redaction leaves ``[XXX]@gmail.com`` (no personal part left;
   left alone). Obfuscations such as ``name (at) host (dot) com`` do not occur in the NHTSA files that were
   sampled and are **not** handled.
2. **International numbers with a ``+``** -- ``+49 170 1234567``, ``+44 (0)20 7946 0958``,
   ``+1 555 123 4567``: a plus sign, a country code and 8 to 15 digits in total (E.164), separated by
   spaces, dots, dashes or brackets. Also the ``00`` form with a separator after the country code
   (``0049 170 1234567``).
3. **North American numbers with phone structure** (NANP, ``+1`` / ``1`` prefix optional): ``(555) 123-4567``,
   ``(555)123-4567``, ``555-123-4567``, ``555.123.4567``, ``555 123 4567``, ``1-800-555-1234``. Structure
   means: area code and exchange start with 2-9, and the three groups are separated by a dash, dot or space
   (or the area code is in brackets). A run that continues with more digits or ``-digit`` / ``.digit`` is not
   a phone number (part and case numbers) and is left alone; so is a run glued to letters or to digits plus
   a dash or dot (``3000-009-555-123-4567``).
4. **Numbers after a phone word** -- ``phone``, ``tel``, ``telefon``, ``handy``, ``mobil(e)``, ``cell``,
   ``fax``, ``rufnummer``, ``call(ed/ing)``, ``text(ed)``, ``reach``, ``contact``, ``anruf`` followed only by
   filler words (``number``, ``no.``, ``at``, ``is``, ``me``, ``unter``, ``:``, ``#`` ...) and then 7 to 15
   digits that may be separated by spaces, dots, dashes, brackets or ``/``. This is what catches the bare
   10-digit run (``phone number: 2815551234``), local numbers (``call 555-1234``) and national German numbers
   (``Tel. 0170 1234567``, ``Handy: 030/1234567``). The context word is kept, only the number is replaced.

What is deliberately **not** replaced (precision first)
-------------------------------------------------------
A bare digit run without a phone word before it. Measured on real complaints, such runs are overwhelmingly
manufacturer campaign numbers (``2022030003``), part numbers and case numbers, never telephone numbers that a
complainant typed without a context word. So these stay: VINs (17 characters with letters), NHTSA campaign
numbers (``23V456000``, ``21V-123``), ODI numbers, manufacturer campaign numbers, mileage (``45,000``),
amounts, dates (``05/15/2024``, ``2024-05-15``; also guarded after a phone word), model years, tire pressures
and part numbers. Vanity numbers (``1-800-FLY-FORD``) and numbers written in words are not detected.

Toll-free numbers
-----------------
Most telephone numbers in complaint narratives are businesses: the manufacturer's customer service line, the
NHTSA hotline (``1-888-327-4236``), dealers. The SRS says "phone numbers", so they are replaced by default.
``keep_toll_free=True`` keeps the toll-free area codes (800, 833, 844, 855, 866, 877, 888) in the NANP
rules; the setting is off by default (see the DATA-06 report).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Final

Scrubber = Callable[[str], str]
"""``text -> text``. A scrubber must be deterministic: the same input always gives the same output."""

REMOVED: Final = "[removed]"
"""The literal that replaces an e-mail address or phone number (NFR-PRIV-03)."""

TOLL_FREE_AREA_CODES: Final = frozenset({"800", "833", "844", "855", "866", "877", "888"})

_DIGIT = re.compile(r"\d")

_EMAIL = re.compile(
    r"""
    (?<![\w.%+'-])                       # start of the local part
    [\w.%+'-]+                           # local part
    @
    (?:[^\W_](?:[\w-]*[^\W_])?\.)+       # one or more domain labels, each followed by a dot
    [^\W\d_]{2,24}                       # top-level domain: letters only
    """,
    re.VERBOSE,
)

_EXTENSION = r"(?:[ ,;]{0,2}(?:ext(?:ension)?\.?|x)[ ]?[:#]?[ ]?\d{1,6}(?!\d))?"

_INTERNATIONAL = re.compile(
    rf"""
    (?<![\w+])(?<!\d[.\-])
    (?:
        \+[ ]?\d{{1,3}}(?:[ .()\-]{{0,2}}\d){{6,13}}
      | 00[1-9]\d{{0,2}}[ .\-](?:[ .()\-]{{0,2}}\d){{6,13}}
    )
    (?!\d)
    {_EXTENSION}
    """,
    re.VERBOSE | re.IGNORECASE,
)

_NANP = re.compile(
    rf"""
    (?:
        (?<![\d+])
        (?:\+?1[ .\-]?)?
        \([ ]?[2-9]\d\d[ ]?\)[ .\-]?[2-9]\d\d[ .\-]?\d{{4}}
      |
        (?<![\w+])(?<!\d[.\-])
        (?:\+?1[ .\-]?)?
        [2-9]\d\d[ .\-][2-9]\d\d[ .\-]\d{{4}}
    )
    (?!\d)(?![.\-]\d)
    {_EXTENSION}
    """,
    re.VERBOSE | re.IGNORECASE,
)

_PHONE_WORD = (
    r"(?:phone|telephone|tel|telefon|telefonnummer|handy|handynummer|mobile|mobil|cell(?:phone)?|fax|ph"
    r"|rufnummer|call(?:ed|ing)?|text(?:ed)?|reach|contact|anrufen|anruf)"
)
_FILLER = (
    r"(?:[ ]*(?:(?:number|num|no|nr|at|on|is|me|us|him|her|them|back|unter|ist)\b\.?"
    r"|[#:.,\-\N{EN DASH}]))*[ ]*"
)
_AFTER_PHONE_WORD = re.compile(
    rf"""
    (?P<context>(?<![\w])(?:{_PHONE_WORD})\b{_FILLER})
    (?P<number>\+?\(?\d(?:[ ().\-/]{{0,2}}\d){{5,19}})
    (?!\w)
    {_EXTENSION}
    """,
    re.VERBOSE | re.IGNORECASE,
)

_DATE_LIKE = re.compile(r"\d{1,2}[/.\-]\d{1,2}[/.\-]\d{2,4}|\d{4}[/.\-]\d{1,2}[/.\-]\d{1,2}")
_EXTENSION_TAIL = re.compile(r"[ ,;]{0,2}(?:ext(?:ension)?\.?|x)[ ]?[:#]?[ ]?\d{1,6}$", re.IGNORECASE)


def _digits(text: str) -> str:
    return "".join(ch for ch in text if ch.isdigit())


def _without_extension(span: str) -> str:
    return _EXTENSION_TAIL.sub("", span)


class _Scrub:
    """One scrub pass over a text: the rule order and the running count (private, used by the API)."""

    def __init__(self, *, keep_toll_free: bool) -> None:
        self.keep_toll_free = keep_toll_free
        self.count = 0

    def _replace(self) -> str:
        self.count += 1
        return REMOVED

    def email(self, match: re.Match[str]) -> str:
        return self._replace()

    def international(self, match: re.Match[str]) -> str:
        span = match.group(0)
        digits = _digits(_without_extension(span))
        if digits.startswith("00"):
            digits = digits[2:]
        if not 8 <= len(digits) <= 15:
            return span
        return self._replace()

    def nanp(self, match: re.Match[str]) -> str:
        span = match.group(0)
        digits = _digits(_without_extension(span))
        national = digits[1:] if len(digits) == 11 else digits
        if self.keep_toll_free and national[:3] in TOLL_FREE_AREA_CODES:
            return span
        return self._replace()

    def after_phone_word(self, match: re.Match[str]) -> str:
        number = match.group("number")
        digits = _digits(number)
        if not 7 <= len(digits) <= 15 or _DATE_LIKE.fullmatch(number):
            return match.group(0)
        if self.keep_toll_free and len(digits) in (10, 11) and digits[-10:-7] in TOLL_FREE_AREA_CODES:
            return match.group(0)
        self.count += 1
        return match.group("context") + REMOVED


def scrub_text_counting(text: str, *, keep_toll_free: bool = False) -> tuple[str, int]:
    """Replace e-mail addresses and phone numbers by ``[removed]``: ``(new_text, replacements)``.

    Stateless, deterministic and idempotent (see the module docs for the rules).
    """
    has_at = "@" in text
    if not has_at and _DIGIT.search(text) is None:
        return text, 0
    run = _Scrub(keep_toll_free=keep_toll_free)
    if has_at:
        text = _EMAIL.sub(run.email, text)
    text = _INTERNATIONAL.sub(run.international, text)
    text = _NANP.sub(run.nanp, text)
    text = _AFTER_PHONE_WORD.sub(run.after_phone_word, text)
    return text, run.count


def scrub_text(text: str) -> str:
    """Remove e-mail addresses and phone numbers from free text (stateless; no count)."""
    return scrub_text_counting(text)[0]


class PiiScrubber:
    """A :data:`Scrubber` that counts its replacements: ``scrubber(text)`` and ``scrubber.replacements``.

    Not thread-safe (a plain integer counter). Use one instance per ingestion run; ``replacements`` is the
    total over every text scrubbed with it since creation or the last :meth:`reset`.
    """

    def __init__(self, *, keep_toll_free: bool = False) -> None:
        self.keep_toll_free = keep_toll_free
        self.replacements = 0

    def __call__(self, text: str) -> str:
        scrubbed, count = scrub_text_counting(text, keep_toll_free=self.keep_toll_free)
        self.replacements += count
        return scrubbed

    def reset(self) -> None:
        """Set the running total back to zero."""
        self.replacements = 0


__all__ = [
    "REMOVED",
    "TOLL_FREE_AREA_CODES",
    "PiiScrubber",
    "Scrubber",
    "scrub_text",
    "scrub_text_counting",
]
