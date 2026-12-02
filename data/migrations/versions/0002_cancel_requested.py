"""Cancel request column for ingestion runs (D-33, FR-ADM-02).

The API no longer updates ``ingestion_runs.status``. To cancel a run it sets ``cancel_requested_at`` (the
only column it may update). The ingestion job polls the column between batches, stops, and finishes the run
itself: ``partial`` when records were written, ``cancelled`` otherwise, with ``finished_at`` set (which the
``finished_when_done`` check requires).

Revision ID: 0002_cancel_requested
Revises: 0001_initial
Create Date: 2026-12-02
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0002_cancel_requested"
down_revision: str | None = "0001_initial"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

API_ROLE = "aletheia_api"


def _execute(statement: str) -> None:
    op.get_bind().exec_driver_sql(statement)


def upgrade() -> None:
    _execute("ALTER TABLE ingestion_runs ADD COLUMN cancel_requested_at timestamptz")
    _execute(f"REVOKE UPDATE (status) ON ingestion_runs FROM {API_ROLE}")
    _execute(f"GRANT UPDATE (cancel_requested_at) ON ingestion_runs TO {API_ROLE}")


def downgrade() -> None:
    _execute(f"REVOKE UPDATE (cancel_requested_at) ON ingestion_runs FROM {API_ROLE}")
    _execute(f"GRANT UPDATE (status) ON ingestion_runs TO {API_ROLE}")
    _execute("ALTER TABLE ingestion_runs DROP COLUMN cancel_requested_at")
