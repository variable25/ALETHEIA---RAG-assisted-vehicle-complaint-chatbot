"""Shared domain models: records, vehicles, components, chunks, citations, filters, ID helpers."""

from .chunks import Chunk, Citation
from .enums import RecordType
from .filters import Filters
from .ids import (
    complaint_id,
    extract_campaign_numbers,
    is_campaign_number,
    is_odi_number,
    make_content_hash,
    make_record_id,
    parse_record_id,
    recall_id,
)
from .records import AnyRecord, Complaint, Recall, Record, parse_record
from .vehicles import ComponentRef, Vehicle, canonical_name, compute_vehicle_summary

__all__ = [
    "AnyRecord",
    "Chunk",
    "Citation",
    "Complaint",
    "ComponentRef",
    "Filters",
    "Recall",
    "Record",
    "RecordType",
    "Vehicle",
    "canonical_name",
    "complaint_id",
    "compute_vehicle_summary",
    "extract_campaign_numbers",
    "is_campaign_number",
    "is_odi_number",
    "make_content_hash",
    "make_record_id",
    "parse_record",
    "parse_record_id",
    "recall_id",
]
