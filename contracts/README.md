# contracts/ — Shared contracts (owner: Lead)

- `openapi.yaml` — the API contract (OpenAPI 3.1). Backend implements it; Frontend and QA build against it; QA's contract test checks the running API matches it.

Changes only through the lead, with a version bump in `info.version`.
