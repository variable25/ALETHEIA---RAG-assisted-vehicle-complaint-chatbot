# qa/ — Evaluation and cross-cutting tests (owner: QA)

Python package `aletheia_qa` (src layout) plus Playwright (TypeScript) for end-to-end tests.

```
qa/
├── src/aletheia_qa/
│   ├── evals/       Test-set loader, eval runner (cost estimate, 5 parallel), run storage
│   ├── metrics/     Retrieval metrics (hit@k, recall@10, MRR), refusal / language accuracy
│   └── judge/       LLM judge (faithfulness, citation precision) and calibration
├── testsets/        Versioned test sets, e.g. testset-v1.0.0.jsonl
├── contract/        API contract tests against ../contracts/openapi.yaml
├── security/        Injection, XSS, rate-limit and spend-cap tests
└── e2e/             Playwright flows + axe-core accessibility checks
```
Unit tests for each team's code live in that team's own `tests/` folder.
