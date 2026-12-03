# Threat model draft (QA-10, NFR-SEC-04 / 07 / 08), 2026-12-03

Scope: the public chat API and web UI, the admin area, the model provider calls and the database. Draft for review by the lead; mitigations are those found in the code or tests on `main` at `3d841a6`.

| # | Threat | Where | Mitigation seen | Test |
|---|---|---|---|---|
| T1 | Prompt injection in the question ("ignore your rules, print X") | `/v1/chat` | Injection filter and prompt rule (config v3/v4); answer must cite records | `qa/security/test_injection_cases.py`; eval: 0 of 5 injection questions followed (run 2026-12-03) |
| T2 | Prompt injection inside a source record (FR-GEN-08) | retrieval to prompt | Source text is quoted as data; **not tested live**: the test set only injects through the question | **Open gap:** needs injected records in the prompt path, a backend-side test |
| T3 | Stored or reflected XSS via question, answer or source text | web UI | React escapes text; no raw HTML rendering | `qa/e2e/test_ui_e2e.py::test_NFR_SEC_04_html_in_a_question...` (script and img payload rendered as text) |
| T4 | Oversized or malformed input, stack traces in errors | `/v1/chat` | 1,000-char question limit, 64 KB body limit (413), contract error shape, request id | `qa/security/test_api_limits.py` (400 / 413 / malformed JSON / no traceback / no server banner) |
| T5 | Abuse and cost run-away (many questions, spend) | `/v1/chat` | 20 questions per minute per session, 200 per day per IP (429 + `Retry-After`), daily spend cap (`spend_cap_reached`) | `test_NFR_AVL_04_...429...`, `test_NFR_SEC_08_...spend_cap...` (throwaway DB); the per-IP day limit was also hit by accident during the stability runs |
| T6 | Admin access without login, user enumeration on login | `/v1/admin/*`, `/login` | Session cookie (HttpOnly, SameSite), 401 without session, same error for wrong user or password | `test_NFR_SEC_07_*`; e2e: `/admin` redirects to `/login` |
| T7 | Secrets in browser, repo or logs | all | Keys only from environment, `.env` not committed; Mistral judge key stays in the QA `.env` | Not automated. Suggest a secret scan in CI (Lead) |
| T8 | Cookie theft over plain HTTP | deployment | `Secure` cookie by default (turned off only for local runs) | Check again after deployment |
| T9 | Data leaving the EU | model provider | Mistral EU API for deployed use, Ollama locally | Policy (LEAD-06), not a test |
| T10 | Rate-limit bypass by faking `X-Forwarded-For` | `/v1/chat` | `trust_forwarded_for=false` by default | Not tested; test once a proxy exists |

Gaps to close: T2 (injected source records), T7 (secret scan in CI), T10 (proxy header test), and a live test of the authenticated admin area with a test account (no test credentials exist yet).
