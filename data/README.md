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
