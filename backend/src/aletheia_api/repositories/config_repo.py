"""Mirror of the config files in ``pipeline_configs`` (FR-ADM-03, FR-ADM-04; D-18).

The API role may INSERT configs and UPDATE only ``is_active`` (NFR-SEC-03). A config row is therefore never
rewritten: a changed file is a new version, which is exactly the rule for configs. Synchronous: call with
``asyncio.to_thread``.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any

from psycopg import sql
from psycopg.types.json import Jsonb

from aletheia_api.repositories.chunk_repo import ConnectionFactory, translate_db_errors

_ROWS = sql.SQL(
    """SELECT c.id, c.name, c.version, c.settings, c.file_path, c.file_sha256, c.is_active,
              coalesce(u.eval_runs, 0)
       FROM pipeline_configs c
       LEFT JOIN (SELECT config_id, count(*) AS eval_runs FROM eval_runs GROUP BY config_id) u
              ON u.config_id = c.id
       ORDER BY c.name, c.version"""
)
_INSERT = sql.SQL(
    """INSERT INTO pipeline_configs (name, version, settings, file_path, file_sha256)
       VALUES (%(name)s, %(version)s, %(settings)s, %(file_path)s, %(sha)s)
       ON CONFLICT (name, version) DO NOTHING"""
)
_DEACTIVATE = sql.SQL("UPDATE pipeline_configs SET is_active = false WHERE is_active")
_ACTIVATE = sql.SQL("UPDATE pipeline_configs SET is_active = true WHERE id = %(id)s")
# Every chunk of the strategy needs a vector of the model, and there must be at least one chunk.
_EMBEDDINGS = sql.SQL(
    """SELECT EXISTS (SELECT 1 FROM chunks WHERE chunking_strategy = %(strategy)s)
          AND NOT EXISTS (
              SELECT 1 FROM chunks c WHERE c.chunking_strategy = %(strategy)s AND NOT EXISTS (
                  SELECT 1 FROM embeddings e WHERE e.chunk_id = c.id AND e.embedding_model = %(model)s))"""
)


@dataclass(frozen=True, slots=True)
class ConfigRow:
    id: uuid.UUID
    name: str
    version: int
    settings: dict[str, Any]
    file_path: str
    file_sha256: str
    is_active: bool
    eval_runs: int

    @property
    def key(self) -> str:
        return f"{self.name}.v{self.version}"


class ConfigRepository:
    def __init__(self, connect: ConnectionFactory) -> None:
        self._connect = connect

    def rows(self) -> list[ConfigRow]:
        with translate_db_errors("config_rows"), self._connect() as conn:
            rows = conn.execute(_ROWS).fetchall()
        return [
            ConfigRow(
                id=r[0],
                name=r[1],
                version=int(r[2]),
                settings=dict(r[3] or {}),
                file_path=r[4],
                file_sha256=r[5].strip(),
                is_active=bool(r[6]),
                eval_runs=int(r[7]),
            )
            for r in rows
        ]

    def insert(self, name: str, version: int, settings: dict[str, Any], file_path: str, sha256: str) -> None:
        """Add a config the first time it is seen. An existing (name, version) is left alone."""
        with translate_db_errors("config_insert"), self._connect() as conn:
            conn.execute(
                _INSERT,
                {
                    "name": name,
                    "version": version,
                    "settings": Jsonb(settings),
                    "file_path": file_path,
                    "sha": sha256,
                },
            )

    def activate(self, config_id: uuid.UUID) -> None:
        """Make exactly one config active, in one transaction (the unique index allows only one)."""
        with translate_db_errors("config_activate"), self._connect() as conn, conn.transaction():
            conn.execute(_DEACTIVATE)
            conn.execute(_ACTIVATE, {"id": config_id})

    def embeddings_complete(self, strategy: str, model: str) -> bool:
        with translate_db_errors("config_embeddings"), self._connect() as conn:
            row = conn.execute(_EMBEDDINGS, {"strategy": strategy, "model": model}).fetchone()
        return bool(row and row[0])
