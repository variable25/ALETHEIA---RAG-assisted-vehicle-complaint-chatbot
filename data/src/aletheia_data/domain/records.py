"""Source records: ``Recall`` and ``Complaint`` (class diagram 1, schema decision S-1).

The models mirror the ``records``, ``record_vehicles`` and ``record_components`` tables in
``docs/technical/db-schema.md``, including the CHECK constraints:

* ``id_matches_type``: ``id == "<type>:<source_id>"``
* ``recall_fields``: a recall has a report date and a defect summary
* ``complaint_fields``: a complaint has a narrative
* primary keys of the child tables: no duplicate vehicle (make, model, year) and no duplicate
  ``component_raw`` inside one record
"""

from datetime import date
from typing import Annotated, Final, Literal
from uuid import UUID

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    TypeAdapter,
    field_validator,
    model_validator,
)

from .enums import RecordType
from .ids import make_record_id
from .vehicles import ComponentRef, Vehicle

NHTSA_RECALL_URL: Final = "https://www.nhtsa.gov/recalls?nhtsaId="

_INT4_MAX: Final = 2**31 - 1
_INT2_MAX: Final = 2**15 - 1

_NonBlank = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
_Sha256Hex = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]


def _require_text(value: str) -> str:
    if not value.strip():
        raise ValueError("must not be blank")
    return value


class Record(BaseModel):
    """Abstract base of a source record. Instantiate ``Recall`` or ``Complaint``.

    ``body_text`` is the exact text that gets chunked; chunk offsets point into it, so it is stored
    verbatim and never trimmed by validation.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    type: RecordType
    source_id: str
    title: _NonBlank
    vehicle_summary: _NonBlank
    vehicles: list[Vehicle] = Field(min_length=1)
    components: list[ComponentRef] = Field(min_length=1)
    body_text: str
    content_hash: _Sha256Hex
    source_file: _NonBlank
    retrieved_at: AwareDatetime
    last_ingestion_run_id: UUID

    _body_not_blank = field_validator("body_text")(_require_text)

    @model_validator(mode="after")
    def _check_record(self) -> "Record":
        if type(self) is Record:
            raise ValueError("Record is abstract; use Recall or Complaint")
        expected = make_record_id(self.type, self.source_id)
        if self.id != expected or self.source_id != expected.partition(":")[2]:
            raise ValueError(f"id {self.id!r} does not match type and source_id (expected {expected!r})")
        vehicle_keys = [(v.make, v.model, v.model_year) for v in self.vehicles]
        if len(set(vehicle_keys)) != len(vehicle_keys):
            raise ValueError("duplicate vehicle (make, model, model_year)")
        raws = [c.component_raw for c in self.components]
        if len(set(raws)) != len(raws):
            raise ValueError("duplicate component_raw")
        return self

    def text_for_chunking(self) -> str:
        """The text the chunker splits (``body_text``); chunk offsets point into it."""
        return self.body_text

    def nhtsa_url(self) -> str | None:
        """Public NHTSA page for the record, or None when there is no stable public URL."""
        return None


class Recall(Record):
    """A recall campaign. One record per campaign number; all vehicles and components are collected."""

    type: Literal[RecordType.RECALL] = RecordType.RECALL  # pyright: ignore[reportIncompatibleVariableOverride]
    report_date: date
    defect_summary: _NonBlank
    consequence: str = ""
    remedy: str = ""
    manufacturer: str = ""
    potentially_affected: int | None = Field(default=None, ge=0, le=_INT4_MAX)

    @property
    def campaign_no(self) -> str:
        """The NHTSA campaign number (same as ``source_id``)."""
        return self.source_id

    def nhtsa_url(self) -> str | None:
        """NHTSA recall page for the campaign: ``https://www.nhtsa.gov/recalls?nhtsaId=<campaign>``."""
        return f"{NHTSA_RECALL_URL}{self.source_id}"


class Complaint(Record):
    """An owner complaint. One record per ODI number; all components are collected."""

    type: Literal[RecordType.COMPLAINT] = RecordType.COMPLAINT  # pyright: ignore[reportIncompatibleVariableOverride]
    incident_date: date | None = None
    complaint_date: date
    narrative: _NonBlank
    crash: bool = False
    fire: bool = False
    injuries: int = Field(default=0, ge=0, le=_INT2_MAX)
    deaths: int = Field(default=0, ge=0, le=_INT2_MAX)

    @property
    def odi_no(self) -> str:
        """The ODI complaint number (same as ``source_id``)."""
        return self.source_id

    def nhtsa_url(self) -> str | None:
        """Always None: NHTSA offers no stable public page for a single complaint (ODI number)."""
        return None


AnyRecord = Annotated[Recall | Complaint, Field(discriminator="type")]
"""Union of the concrete records, discriminated on ``type`` (for parsing stored or API data)."""

_ANY_RECORD_ADAPTER: TypeAdapter[Recall | Complaint] = TypeAdapter(AnyRecord)


def parse_record(data: object) -> Recall | Complaint:
    """Validate a mapping (for example a database row or API payload) into the right record class."""
    return _ANY_RECORD_ADAPTER.validate_python(data)
