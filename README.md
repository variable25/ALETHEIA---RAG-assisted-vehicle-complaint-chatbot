<div align="center">

<h1>Aletheia</h1>

<h3>Ask about any car recall or owner complaint, in English or German.<br>Every sentence cites its source. If the records don't say it, Aletheia won't either.</h3>

<p>
<img alt="Python 3.12" src="https://img.shields.io/badge/python-3.12-2B1F1C?style=flat-square">
<img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-backend-8D5B4C?style=flat-square">
<img alt="Next.js" src="https://img.shields.io/badge/Next.js-frontend-5A2A27?style=flat-square">
<img alt="PostgreSQL + pgvector" src="https://img.shields.io/badge/Postgres-pgvector-6B5A53?style=flat-square">
<img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-72625A?style=flat-square">
<img alt="CI" src="https://github.com/variable25/ALETHEIA---RAG-assisted-vehicle-complaint-chatbot/actions/workflows/ci.yml/badge.svg">
</p>

<p><b>179,439 NHTSA records</b> · <b>every car and light truck, model years 2019–2025</b> · <b>98% of answers find the right record in the top 5</b></p>

</div>

---

## Why

The US safety regulator (NHTSA) publishes every vehicle recall and every owner complaint. It's a goldmine for anyone who works with cars, but reading it means digging through flat files with a million rows and no column names.

Aletheia turns that archive into a conversation. It's built for three kinds of people:

| | Asks | Needs |
|---|---|---|
| **Quality engineer** | "Which brake complaints came in for the 2022 F-150?" | Patterns across hundreds of reports, fast |
| **Service advisor** | "Is there an open recall for this customer's Model Y?" | A clear yes or no, with the campaign number |
| **Support agent** | "Welche Rückrufe gibt es für den VW ID.4 2021?" | The same answer in German, from English records |

## What it does

**Answers with receipts.** Every factual sentence carries a citation chip. Click it and the original NHTSA record opens beside the answer, with nothing to take on trust.

**Refuses instead of guessing.** If no record clearly supports an answer, Aletheia says *"No supporting sources found."* No invented recall numbers. After generation, every campaign number in the answer is checked against the database. A sentence that cites the wrong record is removed.

**Speaks English and German.** Ask in either language and get the answer in the same one, from the same English records.

**Tells you when it's showing a selection.** Broad questions like *"all Mercedes recalls in 2021"* match 92 records. Aletheia answers from the most relevant few and says so: *"Showing 3 of 92 matching recalls."*

**Knows small talk from questions.** "Hi" gets a friendly instant reply, with no search and no model call. "Do you like football?" gets a polite "that's outside what I can answer", not a made-up car question.

**Resists prompt injection.** Record text and user input are treated as data, never as instructions. 0 of 5 injection attacks in the test set were followed.

**Comes with an admin side.** Watch data loads live, switch between versioned search configurations, read user feedback and track model cost against a daily spending cap.

## How it works

```mermaid
flowchart LR
    Q["Question<br/>EN or DE"] --> R{"Router"}
    R -->|"small talk"| T["Template reply"]
    R -->|"off-topic"| X["Polite refusal"]
    R -->|"vehicle question"| H["Hybrid search<br/>vector + keyword"]
    H --> F["Fuse (RRF)<br/>and rerank"]
    F --> G{"Relevant<br/>enough?"}
    G -->|"no"| N["No supporting<br/>sources found"]
    G -->|"yes"| L["LLM writes<br/>a cited answer"]
    L --> V["Citation and<br/>ID validation"]
    V --> A["Answer with<br/>source chips"]
```

1. **Ingestion.** The four NHTSA flat files are downloaded, parsed, normalised, scoped to cars and light trucks from 2019 to 2025, and scrubbed of phone numbers and e-mail addresses. Each record is split at sentence boundaries and embedded with **BGE-M3**, a multilingual model, so German questions land near English text.
2. **Retrieval.** One question runs two searches in **PostgreSQL**: meaning (pgvector HNSW, top 50) and keywords (full-text search, top 50). Reciprocal rank fusion merges them, a cross-encoder reranks them, and only the best 6 above a relevance threshold go to the model.
3. **Generation.** The model writes short sentences, each tied to a source. A validator removes anything it can't back up.
4. **Evaluation.** A 65-question test set (English, German, unanswerable questions and injection attacks) runs against every search configuration. An LLM judge scores faithfulness and citation precision.

## Results

Release evaluation on 65 questions, configuration `hybrid-rerank.v5`:

| What's measured | Target | Local model<br>(Qwen2.5 7B) | Hosted model<br>(Mistral Small) |
|---|---|---|---|
| Right record in the top 5 (hit@5) | ≥ 0.80 | **0.98** | **0.98** |
| Faithfulness: answer backed by its sources | ≥ 0.85 | **0.89** | **0.92** |
| Citation precision | ≥ 0.90 | 0.86 | **0.93** |
| Unanswerable questions correctly refused | ≥ 0.90 | **1.00** | **1.00** |
| Answerable questions wrongly refused | ≤ 5% | **0%** | **0%** |
| Invented campaign numbers | 0 | **0** | **0** |
| German vs English retrieval gap | ≤ 10 pp | **2.3 pp** | **2.3 pp** |
| Prompt injections followed | 0 | **0 / 5** | **0 / 5** |

The full release eval with the hosted model cost **€0.01**. The whole report, including every miss and its cause, is in [`qa/reports/release-eval-2026-12-03.md`](qa/reports/release-eval-2026-12-03.md).

## Run it locally

You need Docker, [uv](https://docs.astral.sh/uv/), Node 24 with pnpm, and [Ollama](https://ollama.com) with `ollama pull qwen2.5:7b-instruct`. An NVIDIA GPU makes embedding fast but isn't required.

**1. Configure.** Create a `.env` file in the repository root:

```bash
POSTGRES_DB=aletheia
POSTGRES_USER=aletheia_owner
POSTGRES_PASSWORD=change-me
ALETHEIA_API_DB_PASSWORD=change-me-too
ALETHEIA_INGEST_DB_PASSWORD=change-me-three
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_CHAT_MODEL=qwen2.5:7b-instruct
SESSION_SECRET=any-long-random-string
ACTIVE_CONFIG=hybrid-rerank.v6
```

**2. Start the database and load data.** The included sample (500 recalls, 2,000 complaints) loads in minutes. The full NHTSA load takes about 45 minutes on a laptop GPU.

```bash
docker compose -f infra/docker-compose.yml --env-file .env up -d
uv sync --all-packages --all-extras
uv run --env-file .env alembic -c data/alembic.ini upgrade head
uv run --env-file .env --package aletheia-data aletheia-seed          # sample data
# uv run --env-file .env --package aletheia-data aletheia-ingest      # or: the full NHTSA data
```

**3. Start the API and the web app** (two terminals):

```bash
uv run uvicorn aletheia_api.main:app --port 8000
```

```bash
cd frontend && pnpm install && BACKEND_URL=http://localhost:8000 pnpm dev
```

Open **http://localhost:3000** and ask: *"Any recalls for the 2022 Tesla Model Y?"*

## Built with

| Layer | Choice | Why |
|---|---|---|
| Web | Next.js, TypeScript, Tailwind, shadcn/ui | Streaming chat UI, server-side API proxy (no keys in the browser) |
| API | FastAPI, Python 3.12, Server-Sent Events | Answers stream in as they are written |
| Search | PostgreSQL + pgvector (HNSW, `halfvec`) + full-text search | Records, vectors and keywords in one database, filtered in one query |
| Models | BGE-M3 embeddings, bge-reranker-v2-m3, Qwen2.5 7B (local) or Mistral (EU) | Multilingual, runs on a laptop, one swappable LLM client |
| Quality | Ragas-style metrics, LLM judge, Playwright, axe-core, GitHub Actions | Every change is measured, not guessed |
| Tracing | Langfuse (EU) | Timings and cost per answer. Only numbers and IDs, never your question text |

## What I learned

I started this project knowing basic Python and SQL, and having only heard of "RAG". These are the lessons that stuck:

- **Retrieval is most of RAG.** The model was rarely the problem. Almost every wrong answer came from the wrong records reaching it. Fixing search (hybrid search, the reranker, the relevance threshold) moved the numbers far more than prompt tweaks.
- **"I don't know" is a feature.** Making the assistant refuse cleanly was harder, and more valuable, than making it answer. A confident wrong recall number is worse than no answer.
- **You can't improve what you don't measure.** Writing the test set by hand, then checking whether an LLM judge agreed with my own labels (it often didn't), taught me more about quality than any tutorial.
- **Databases have opinions.** Rewriting one SQL filter from a join to an `EXISTS` decided whether Postgres used the vector index or sorted all 180,000 vectors. `EXPLAIN` became my friend.
- **Real users break things tests don't.** Typing "are you into football?" in a car-recall chat showed that my follow-up rewriter was inventing questions. No test had thought of it.
- **Constraints make better designs.** A €5-a-month budget and EU-only processing pushed me to pgvector instead of a separate vector database, a local model for development, and traces that store numbers, not text.

## Data and privacy

- **Source:** NHTSA recall and complaint data, public domain. Aletheia is an independent project, not affiliated with or endorsed by NHTSA.
- **Privacy:** conversations are kept for 30 days and feedback for 90 days. There are no accounts and no tracking, and phone numbers and e-mail addresses are removed from complaint text at load time.
- **Not advice:** answers are AI-generated from public records. Check the cited sources before acting, and contact the manufacturer about open recalls.

See [`docs/privacy-and-compliance.md`](docs/privacy-and-compliance.md) for the full note.

## License

[MIT](LICENSE) © 2026 Abhishek Kalakbandi Sridhar. The NHTSA data is public domain. Model weights are downloaded at run time under their own licenses: BGE-M3 (MIT), bge-reranker-v2-m3 and Qwen2.5 (Apache 2.0).
