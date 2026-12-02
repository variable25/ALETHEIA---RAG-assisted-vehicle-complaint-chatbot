"""Real BGE-M3 through the embedding stage (FR-ING-07). Run with ``pytest -m gpu``; CI skips it.

Needs the ``local`` extra, the cached weights (HF_HOME) and the database. No download happens here.
"""

from __future__ import annotations

import importlib.util
import math
import uuid
from datetime import UTC, date, datetime

import pytest
from aletheia_data.domain import Complaint, make_content_hash
from aletheia_data.domain.ids import complaint_id
from aletheia_data.domain.vehicles import ComponentRef, Vehicle
from aletheia_data.ingestion.embedding import EmbeddingStage, default_embedder
from aletheia_data.ingestion.recordstore import RecordStore
from sqlalchemy import Connection, text

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.integration,
    pytest.mark.skipif(
        importlib.util.find_spec("sentence_transformers") is None,
        reason="the 'local' extra (torch, sentence-transformers) is not installed",
    ),
]

VEHICLE = Vehicle(make="FORD", make_display="Ford", model="F-150", model_display="F-150", model_year=2021)
COMPONENT = ComponentRef(component="Brakes", component_raw="SERVICE BRAKES")
TEXTS = {
    "13000001": "The brake pedal went soft and the truck would not stop at the traffic light.",
    "13000002": "Das Bremspedal wurde weich und das Fahrzeug liess sich nicht anhalten.",
    "13000003": "The infotainment screen froze and the radio restarted by itself.",
}


def _complaint(run_id: uuid.UUID, odi: str, narrative: str) -> Complaint:
    body = f"Complaint {odi}\nNarrative: {narrative}"
    return Complaint(
        id=complaint_id(odi),
        source_id=odi,
        title=f"Complaint {odi}",
        vehicle_summary="Ford F-150 2021",
        vehicles=[VEHICLE],
        components=[COMPONENT],
        body_text=body,
        content_hash=make_content_hash(body),
        source_file="C.zip",
        retrieved_at=datetime(2026, 12, 2, tzinfo=UTC),
        last_ingestion_run_id=run_id,
        complaint_date=date(2021, 4, 5),
        narrative=narrative,
    )


def test_FR_ING_07_real_bge_m3_vectors_are_stored_and_rank_a_translation_first(
    conn: Connection, run_id: uuid.UUID
) -> None:
    RecordStore(conn).upsert([_complaint(run_id, odi, narrative) for odi, narrative in TEXTS.items()])
    embedder = default_embedder()
    result = EmbeddingStage(conn, embedder).run()
    assert (result.embedded, result.failed) == (3, 0)
    assert conn.execute(text("SELECT DISTINCT embedding_model FROM embeddings")).scalars().all() == ["bge-m3"]

    query = embedder.embed(["the brakes do not work"])[0]
    assert math.isclose(sum(v * v for v in query), 1.0, abs_tol=1e-2)
    literal = "[" + ",".join(f"{v:.7g}" for v in query) + "]"
    nearest = (
        conn.execute(
            text(
                "SELECT c.record_id FROM embeddings e JOIN chunks c ON c.id = e.chunk_id "
                "WHERE e.embedding_model = 'bge-m3' ORDER BY e.vector <=> CAST(:q AS halfvec) LIMIT 2"
            ),
            {"q": literal},
        )
        .scalars()
        .all()
    )
    assert set(nearest) == {"complaint:13000001", "complaint:13000002"}  # English and German brake texts
