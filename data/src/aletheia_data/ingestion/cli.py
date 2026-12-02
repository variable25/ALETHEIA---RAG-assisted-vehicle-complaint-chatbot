"""``aletheia-ingest``: run one ingestion (download, load, embed, analyse). See ``pipeline.run_pipeline``.

    aletheia-ingest                         # default scope: all light-vehicle makes, 2019-2025
    aletheia-ingest --makes Ford Tesla --year-from 2020
    aletheia-ingest --no-embed              # records and chunks only
    aletheia-ingest --file recalls.zip --file complaints.zip   # local files, no download

The database role is ``aletheia_ingest`` when ``ALETHEIA_INGEST_DB_PASSWORD`` is set, otherwise the owner.
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

from .pipeline import run_pipeline
from .rawstore import engine_from_env
from .runs import RunError
from .scope import DEFAULT_YEAR_FROM, DEFAULT_YEAR_TO, LoadScope


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run one Aletheia ingestion.")
    parser.add_argument("--makes", nargs="+", help="load only these makes (default: all light vehicles)")
    parser.add_argument("--year-from", type=int, default=DEFAULT_YEAR_FROM)
    parser.add_argument("--year-to", type=int, default=DEFAULT_YEAR_TO)
    parser.add_argument("--no-embed", action="store_true", help="skip the embedding stage")
    parser.add_argument(
        "--file", action="append", type=Path, default=[], help="use a local file, no download"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")

    scope = LoadScope(
        makes=args.makes if args.makes else "all_light", year_from=args.year_from, year_to=args.year_to
    )
    files = [(path.name, path) for path in args.file] or None
    role = "ingest" if os.environ.get("ALETHEIA_INGEST_DB_PASSWORD") else "owner"
    try:
        result = run_pipeline(
            engine_from_env(role),
            scope=scope,
            files=files,
            embed=not args.no_embed,
            log=lambda message: logging.getLogger("ingest").info(message),
        )
    except RunError as exc:
        print(f"ingest: {exc}")
        return 2
    print(
        f"ingest: {result.status}; {result.upsert.inserted} new, {result.upsert.updated} changed, "
        f"{result.upsert.unchanged} unchanged records; {result.total_seconds / 60:.1f} min "
        f"(run {result.run_id})"
    )
    return 0 if result.status in ("success", "no_change") else 1


if __name__ == "__main__":
    raise SystemExit(main())
