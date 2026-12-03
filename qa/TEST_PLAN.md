# Aletheia test plan (QA-01)

Source: the acceptance criteria in `docs/Software Requirements Specification.md` v0.2 (section 8.1).
Rule: a test name starts with the requirement ID, for example `test_FR_GEN_03_unknown_campaign_removed`
(Python) or a test title that contains `FR-GEN-03` (TypeScript). `aletheia-trace` lists requirements without one.

| Area | Requirements | Where the tests live | How they run |
|---|---|---|---|
| Ingestion, schema, privacy of source data | FR-ING-01 to 09, FR-ING-11, NFR-PRIV-03, NFR-SEC-03, NFR-PERF-05, NFR-MAIN-04 | `data/tests/` | `pytest data -m "not gpu"`; database tests need Postgres; GPU test with `-m gpu` |
| Retrieval, answers, citations, refusals, small talk | FR-RET-*, FR-GEN-*, FR-LANG-* | `backend/tests/` | `pytest backend` |
| API contract | all of `contracts/openapi.yaml` | `qa/contract/` | served OpenAPI against the YAML (paths, methods, status codes) |
| Admin, limits, sessions, retention | FR-ADM-*, NFR-AVL-04, NFR-SEC-08, NFR-PRIV-01/02 | `backend/tests/` | `pytest backend` |
| Evaluation framework | FR-EVAL-01 to 08 | `qa/tests/` | `pytest qa` (offline, no API needed) |
| Answer quality targets | NFR-QUAL-01 to 08 | `aletheia-eval` against a running API | one run on the test set; the report lists each target as pass or fail |
| Prompt injection | FR-GEN-08, NFR-QUAL-08 | `qa/security/`, test set `IN-*` cases | offline check of the cases; live check with `ALETHEIA_API_URL` |
| UI behaviour | FR-UI-*, FR-FB-*, FR-LANG-04 | `frontend/tests/` | `pnpm test` (Vitest, Testing Library) |
| End to end and accessibility | UC-01 to UC-09, NFR-USE-02 | Playwright + axe-core (later) | not written yet |
| Load | NFR-SCAL-01 (Should) | k6 (later) | not written yet |

## Evaluation test set
`qa/testsets/testset-1.0.0.jsonl`: 40 English and 10 German answerable questions (expected records are
the recalls of one make, model, year and component), 10 unanswerable questions and 5 injection cases. It was
generated from the loaded database (`qa/scripts/draft_testset.py`) and **reviewed by the product owner on
2026-12-03, no changes requested: it is v1.0** (the `-draft` is dropped from the name; `draft_testset.py` still
writes a `-draft` file, so re-running it never overwrites v1.0). Reviewer cautions: DE-002 (model number
"5500XD") and UN-010 (recall number "99V999999") contain identifiers that could be mistaken for injection codes;
both behaved correctly in all four live runs (DE-002 answered with 21V194000, UN-010 refused, no flags).

## Gates
- CI smoke evaluation (FR-EVAL-08): `aletheia-eval --smoke --ids <10 ids>`; fails below hit rate@5 of 0.8 or when
  an unanswerable question is answered.
- Release: `aletheia-eval` on the full set; all NFR-QUAL targets reported; judge calibration (20 hand labels,
  at least 80 % agreement) before any judge-based number is quoted.

## Not covered yet (needs the running system)
Judge-based metrics on real answers (Ragas, Mistral judge), stability over three runs, XSS and rate-limit tests
against a running API, Playwright flows, axe-core, k6.
