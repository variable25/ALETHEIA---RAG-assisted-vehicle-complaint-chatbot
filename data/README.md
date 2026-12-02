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
