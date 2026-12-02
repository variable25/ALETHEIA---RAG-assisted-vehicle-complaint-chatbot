"""The retention statements of NFR-PRIV-02 (db-schema section 4), run in one transaction.

* Conversations (and with them their messages) 30 days after the last activity.
* Feedback keeps rating, reasons, config and trace for 90 days; its comment and question text go after 30.
* Admin sign-in attempts after 1 day, rate-limit counters after 2 days.

Every statement reports how many rows it touched. The API role may do all of this (NFR-SEC-03).
"""

from __future__ import annotations

from psycopg import sql

from aletheia_api.repositories.chunk_repo import ConnectionFactory, translate_db_errors

STATEMENTS: tuple[tuple[str, sql.SQL], ...] = (
    (
        "feedback_text_removed",
        sql.SQL(
            """UPDATE feedback SET comment = NULL, question_text = NULL
               WHERE created_at < now() - interval '30 days'
                 AND (comment IS NOT NULL OR question_text IS NOT NULL)"""
        ),
    ),
    (
        "conversations_deleted",
        sql.SQL("DELETE FROM conversations WHERE updated_at < now() - interval '30 days'"),
    ),
    ("feedback_deleted", sql.SQL("DELETE FROM feedback WHERE created_at < now() - interval '90 days'")),
    (
        "login_attempts_deleted",
        sql.SQL("DELETE FROM login_attempts WHERE attempted_at < now() - interval '1 day'"),
    ),
    (
        "rate_limit_buckets_deleted",
        sql.SQL("DELETE FROM rate_limit_buckets WHERE window_start < now() - interval '2 days'"),
    ),
)


class RetentionRepository:
    def __init__(self, connect: ConnectionFactory) -> None:
        self._connect = connect

    def run(self) -> dict[str, int]:
        """Apply every retention rule. All or nothing; returns the row count of each rule."""
        counts: dict[str, int] = {}
        with translate_db_errors("retention"), self._connect() as conn, conn.transaction():
            for name, statement in STATEMENTS:
                counts[name] = conn.execute(statement).rowcount
        return counts
