"""Enumerations shared by the domain models."""

from enum import StrEnum


class RecordType(StrEnum):
    """Kind of source record. Values match the ``record_type`` enum in the database."""

    RECALL = "recall"
    COMPLAINT = "complaint"
