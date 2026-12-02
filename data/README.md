# data/ — Ingestion, domain models, database (owner: Data)

Python package `aletheia_data` (src layout).

```
data/
├── src/aletheia_data/
│   ├── domain/        Shared Pydantic models (Record, Recall, Complaint, Vehicle, Chunk, Citation, Filters), record IDs
│   └── ingestion/     Download, parse, normalise, scope filter, PII scrub, chunk, embed, index, report
├── migrations/        Alembic migrations (versions/); 0001_initial implements the schema contract
├── reference/         SOURCES.md, component taxonomy mapping, make deny-list
├── samples/           Small sample dataset for the seed command
└── tests/
    └── fixtures/      A few rows of real NHTSA format for tests
```
Downloaded raw files are never committed (see `.gitignore`).

## Download stage (FR-ING-01)

`ingestion/sources.py` holds the configured source URLs and the raw directory. The four NHTSA files are the
defaults; override them with `ALETHEIA_SOURCE_URLS` (JSON list or comma-separated) and `ALETHEIA_RAW_DIR`
(default `data/raw/`, git-ignored).

- Files are stored unchanged as `<sha256[:12]>_<name>.zip`: identical content is stored once, changed
  content never overwrites an older raw file.
- A network error or any status other than 200 is retried after 2 s, 8 s and 30 s, then `DownloadError` is
  raised and nothing is written (no partial file, no database rows).
- `fetch_sources` compares each checksum with the last `success` / `no_change` run in `raw_files`; when all
  files match, `FetchResult.no_change` is true and the caller skips processing.

## Sample seed (NFR-MAIN-04)

`data/samples/` holds a small, committed sample in the original NHTSA layout: 500 recalls and 2,000
complaints of FORD, TESLA and VOLKSWAGEN, model years 2019-2025 (about 0.9 MB). With the database up and
migrated, one command loads and embeds it:

```
uv run --package aletheia-data aletheia-seed          # GPU when there is one
uv run --package aletheia-data aletheia-seed --cpu    # force the CPU (about 16 minutes on a laptop CPU)
uv run --package aletheia-data aletheia-seed --no-embed   # records and chunks only, seconds
```

It runs the same record stage as a real load and is idempotent. The BGE-M3 weights (several GB) are
downloaded into `HF_HOME` on the first embedding run. `data/scripts/build_sample.py` rebuilds the sample from the
real NHTSA files (deterministic; complaints with an e-mail address or phone number are left out).

## Ingestion run (DATA-09, DATA-10)

```
uv run --package aletheia-data aletheia-ingest                  # download, load, embed, refresh statistics
uv run --package aletheia-data aletheia-ingest --makes Ford --year-from 2020 --no-embed
uv run --package aletheia-data aletheia-ingest --force          # load even when the files are unchanged
uv run --package aletheia-data aletheia-ingest --report latest  # report or live progress of a run (or a run ID)
uv run --package aletheia-data aletheia-ingest --cancel RUN_ID  # stop a running run; what it loaded stays
```

- **Stages** (`pipeline.py`): download, records (parse, normalise, scrub, chunk, upsert), embed, analyze. Each
  writes state, progress and timing into `ingestion_runs.stage_timings` while it runs.
- **Report** (`report.py`): `load_report` / `list_reports` return the shape of the API's `IngestionRun`
  schema: the six contract stages, counts (`read = inserted + updated + unchanged + rejected`), unmapped
  components, tokens, cost, status. The API can return it unchanged.
- **Cancel**: a run whose row is no longer `running` (`runs.request_cancel`, or Ctrl+C) stops at the next check
  (about once a second), keeps what is stored and ends as `cancelled`. A later run continues the work.
- **First full load (2026-12-02):** 179,439 records, 179,487 chunks and vectors, 42.5 minutes on the laptop GPU
  (goal 60), 1.76 GB. A run with unchanged files: 1.6 minutes (goal 2).
- **Indexes** (`indexes.py`): HNSW (cosine, per model), GIN on the chunk text, B-tree on make, model, year and
  component come from the first migration. `EXPLAIN` on the full load shows index use and no sequential scan for
  the filtered vector and full-text queries. The vector query must filter with a correlated `EXISTS`
  (`indexes.VECTOR_QUERY`); the "allowed set" join form makes PostgreSQL sort every vector instead of using HNSW.
