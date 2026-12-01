# backend/ — FastAPI service (owner: Backend)

Python package `aletheia_api` (src layout).

```
backend/
├── src/aletheia_api/
│   ├── api/routes/     HTTP routes: /v1/chat (SSE), conversations, records, filters, feedback, admin, health
│   ├── services/       ChatService and orchestration
│   ├── retrieval/      Filters, vector + full-text search, RRF, rerank, threshold
│   ├── generation/     Router + small talk, answer generation, citation validation, refusals
│   ├── platform/       Sessions, rate limits, spend cap, admin auth, configs, retention, logging
│   └── repositories/   Database access (parameterised SQL, role aletheia_api)
└── tests/
    ├── unit/
    └── integration/
```
Contract: `../contracts/openapi.yaml`. Depends on `model` (LLMClient) and `data` (domain models).
