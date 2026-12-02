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
