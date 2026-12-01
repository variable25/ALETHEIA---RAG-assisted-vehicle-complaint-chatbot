# Aletheia source repository: rules for agents

This is the **code repository** and the only part of the project published on GitHub. Project context, requirements, contracts and plans live in the private planning folder: `<planning>/CLAUDE.md` and `<planning>/docs/`. Your manager's brief gives the location of `<planning>`. **Read `<planning>/CLAUDE.md` first.**

## Folder lock: change code only in your role's folder
| Folder | Owner |
|---|---|
| `backend/`, `model/` | Backend |
| `data/` | Data |
| `qa/` | QA |
| `frontend/` | Frontend |
| `contracts/`, `infra/`, `docs/`, `.github/`, `.claude/`, root files | Lead |

- Never edit another role's folder. If you need a change there, raise it with your manager, who opens a ticket for that owner.
- `contracts/openapi.yaml` changes only through the lead.

## Branches
- One branch per feature: `feature/<feature-name>` (kebab-case, from the ticket).
- Work only on your feature branch, in your own worktree.
- Never commit or push to `main`, never force-push, never merge your own PR.
- Never create, rename or relink remotes.

## Commit messages: this exact format, nothing else
```
<feature-name>: added <what>
<feature-name>: modified <what>
```
Examples:
- `parse-complaints: added complaint row parser`
- `parse-complaints: modified dedupe by ODI number`

- No message body.
- **No `Co-Authored-By` or any other attribution line.**
- One logical change per commit.

## Engineering basics
- Python 3.12 with a uv workspace (`backend`, `model`, `data`, `qa`, src layout), ruff, pyright, pytest. Frontend: pnpm, TypeScript strict, ESLint, Vitest.
- Test names start with the SRS requirement ID, e.g. `test_FR_GEN_03_unknown_campaign_removed`.
- Secrets only via environment variables; `.env.example` holds names only.
- Every model call goes through `LLMClient` in `model/`.
- Worker definitions: `.claude/agents/` (data-worker, backend-worker, qa-worker, frontend-worker, reviewer).
