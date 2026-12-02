"""Record identifiers, identifier extraction and hashing helpers.

Record IDs are stable and human readable: ``recall:<campaign>`` and ``complaint:<odi>``. They match the
``id_matches_type`` CHECK constraint on ``records`` (``id = type || ':' || source_id``).
"""

import hashlib
import re

from .enums import RecordType

_CAMPAIGN_CORE = r"[0-9]{2}[A-Za-z][0-9]{2}[0-9A-Za-z][0-9]{3}"
_CAMPAIGN_FULL = re.compile(_CAMPAIGN_CORE)
# A campaign number inside free text must not be glued to other letters or digits.
_CAMPAIGN_IN_TEXT = re.compile(rf"(?<![A-Za-z0-9])({_CAMPAIGN_CORE})(?![A-Za-z0-9])")
_ODI_FULL = re.compile(r"[0-9]{1,12}")


def is_campaign_number(text: str) -> bool:
    """Return True for an NHTSA campaign number such as ``23V456000`` (2 digits, 1 letter, 6 digits; the fifth
    sequence character can be a letter, as in ``21V00B000``).

    Case-insensitive; surrounding whitespace is ignored.
    """
    return _CAMPAIGN_FULL.fullmatch(text.strip()) is not None


def is_odi_number(text: str) -> bool:
    """Return True for an ODI complaint number: 1 to 12 ASCII digits (surrounding whitespace ignored)."""
    return _ODI_FULL.fullmatch(text.strip()) is not None


def extract_campaign_numbers(text: str) -> list[str]:
    """Find campaign numbers in free text.

    Returns upper-cased numbers in order of first appearance, without duplicates. A match must not be
    attached to further letters or digits (``123V456000X`` yields nothing). Used for identifier matching
    (FR-RET-02) and identifier validation of generated answers (FR-GEN-03).
    """
    found: list[str] = []
    for match in _CAMPAIGN_IN_TEXT.finditer(text):
        value = match.group(1).upper()
        if value not in found:
            found.append(value)
    return found


def recall_id(campaign_no: str) -> str:
    """Build ``recall:<campaign>`` (campaign upper-cased). Raises ValueError on a malformed campaign."""
    value = campaign_no.strip().upper()
    if not is_campaign_number(value):
        raise ValueError(f"invalid campaign number: {campaign_no!r}")
    return f"{RecordType.RECALL.value}:{value}"


def complaint_id(odi_no: str) -> str:
    """Build ``complaint:<odi>``. Raises ValueError when the ODI number is not 1 to 12 digits."""
    value = odi_no.strip()
    if not is_odi_number(value):
        raise ValueError(f"invalid ODI number: {odi_no!r}")
    return f"{RecordType.COMPLAINT.value}:{value}"


def make_record_id(type: RecordType | str, source_id: str) -> str:
    """Build the record ID for a type and source ID, validating the source ID format for that type."""
    record_type = RecordType(type)
    if record_type is RecordType.RECALL:
        return recall_id(source_id)
    return complaint_id(source_id)


def parse_record_id(record_id: str) -> tuple[RecordType, str]:
    """Split ``<type>:<source_id>`` into its parts, validating both. Raises ValueError if malformed.

    The returned source ID is canonical (campaign numbers upper-cased).
    """
    prefix, separator, source_id = record_id.partition(":")
    if not separator:
        raise ValueError(f"invalid record id (missing ':'): {record_id!r}")
    try:
        record_type = RecordType(prefix)
    except ValueError:
        raise ValueError(f"invalid record id (unknown type {prefix!r}): {record_id!r}") from None
    canonical = make_record_id(record_type, source_id)
    return record_type, canonical.partition(":")[2]


def require_canonical_record_id(record_id: str) -> str:
    """Return ``record_id`` unchanged if it is a valid, canonical record ID; raise ValueError otherwise."""
    record_type, source_id = parse_record_id(record_id)
    if make_record_id(record_type, source_id) != record_id:
        raise ValueError(f"record id is not canonical: {record_id!r}")
    return record_id


def _encode_part(part: str | int | None) -> bytes:
    """Encode one hash input unambiguously: a type tag plus a length prefix for text."""
    if part is None:
        return b"N;"
    if isinstance(part, bool):
        return b"B1;" if part else b"B0;"
    if isinstance(part, int):
        return b"I" + str(part).encode("ascii") + b";"
    raw = part.encode("utf-8")
    return b"S" + str(len(raw)).encode("ascii") + b":" + raw


def make_content_hash(body_text: str, *key_fields: str | int | None) -> str:
    """SHA-256 (64 hex chars) over the body text followed by the key fields.

    Every part is written with a type tag and, for text, its byte length, so field boundaries cannot
    collide (``("ab", "c")`` and ``("a", "bc")`` hash differently, and ``None`` differs from ``""``).
    The result is deterministic across runs and platforms. A changed hash triggers re-chunking and
    re-embedding (FR-ING-05).
    """
    digest = hashlib.sha256()
    for part in (body_text, *key_fields):
        digest.update(_encode_part(part))
    return digest.hexdigest()
