# model/ — AI layer (owner: Backend)

Python package `aletheia_model` (src layout). The **only** place that talks to models (C-02).

```
model/
├── src/aletheia_model/
│   ├── providers/     ChatProvider interface + OllamaChat (dev), MistralChat (deployed); LLMClient, price table, cost
│   ├── embeddings/    EmbeddingProvider + BgeM3Embedder (GPU for ingestion, CPU for queries)
│   ├── reranking/     Reranker + BgeReranker
│   └── tracing/       Tracer + LangfuseTracer (offline buffer)
├── prompts/           Versioned prompt files (FR-GEN-07)
├── configs/           Pipeline config YAML files, e.g. hybrid-rerank.v1.yaml (D-18)
└── tests/
```
Used by `backend` (answering) and `data` (corpus embedding).
