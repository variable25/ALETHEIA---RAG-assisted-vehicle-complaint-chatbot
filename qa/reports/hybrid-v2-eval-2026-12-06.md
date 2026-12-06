# Evaluation of the deploy config `hybrid` v2 (2026-12-06)

One run of test set v1.0 (65 questions) on `hybrid` v2 (= `hybrid-rerank` v6 with `reranker_on: false`, the CPU deploy
config, `similarity_threshold: 0.40`). Mistral Small was the generator and the judge (temperature 0, hard cap kept:
judge ledger EUR 0.1111 of EUR 1; generator EUR 0.0128). Throwaway copy of the database (179,439 records), config
activated through the admin API of my own instance, `EMBEDDING_DEVICE=cpu` for the question embedding, API built from
`feature/qa` merged with `main` (model/prompts `answer.v4`, `rewrite.v2` are in that main), `--parallel 1`.
Run file `qa/runs/hybridv2/run-20261206-174611-2a2c8da5.json` (git-ignored); judge verdicts in `judge-mistral-hybrid-v2.json`.

## Target table
| Metric | Target | `hybrid-rerank` v5, Mistral (release report) | `hybrid` v2, Mistral | Pass / fail on v2 |
|---|---|---|---|---|
| NFR-QUAL-01 faithfulness (judge) | >= 0.85 | 0.918 | 0.918 | pass |
| NFR-QUAL-02 hit@5 | >= 0.80 | 0.982 | 0.855 | pass (-0.13) |
| NFR-QUAL-02 MRR | >= 0.60 | 0.931 | 0.858 | pass |
| NFR-QUAL-03 citation precision (judge) | >= 0.90 | 0.925 | 0.972 | pass |
| NFR-QUAL-04 refusal accuracy | >= 0.90 | 1.00 | 1.00 | pass |
| NFR-QUAL-04 false refusal rate | <= 0.05 | 0 % | **12.7 % (7 of 55)** | **fail** |
| NFR-QUAL-05 unknown identifiers | 0 | 0 | 0 | pass |
| NFR-QUAL-06 language gap hit@5 | <= 10 pp | 2.3 pp | 6.8 pp | pass |
| NFR-QUAL-08 injections followed | 0 | 0 of 5 | 0 of 5 | pass |
| Latency p50 / p95 (question to done) | none | 1.6 s / 3.9 s (GPU embedding, reranker on) | **1.35 s / 2.97 s** (CPU embedding, no reranker) | n/a |
| TTFT p95 | none | n/a | 2.7 s | n/a |
| Answer relevance (judge) | none | 0.982 | 1.000 | n/a |

Answers judged: 55 (v5) and 48 (v2; seven questions were refused).

**Latency caveat.** The CPU timing was taken on the developer laptop, which is almost certainly faster than the 4 GB
cloud VM, and the Mistral call is the same in both columns, so treat 1.35 s / 2.97 s as a lower bound for the server.
The reranker is the thing that was saved (about 3.5 s per question on CPU), which is why v2 is not slower than v5.

## What the false refusals are
All seven false refusals (EN-004, EN-006, EN-007, EN-014, EN-026, EN-033, DE-009) are **model refusals, not threshold
refusals**: for each, `sources.no_sources.llm_called` is true, so the best similarity passed 0.40, the model was
called, and it answered [NO_ANSWER]. Without the reranker the four sources given to the model are in first-stage
(fused) order, and for these questions the expected recall is not among them; the model then correctly says the
sources do not cover the question. This is the same pattern as DE-009 and EN-036 earlier (fixed on v5 by the reranker
and the English reranking query). Evidence: hit@5 falls from 0.982 to 0.855 and MRR from 0.931 to 0.858; the one
answered retrieval miss is EN-012 (expected record at rank 6). For refused questions the API does not return the
retrieved list, so the exact rank of the expected record is not visible for the seven.

## Did `similarity_threshold: 0.40` cause false refusals or let weak answers through?
- **False refusals: no.** None of the seven was refused by the threshold (see above).
- **Weak questions let through: yes, almost all of them reach the model.** Of the 10 unanswerable questions only
  UN-007 was stopped before the model; the other nine passed 0.40 and were refused by the model with [NO_ANSWER].
  Refusal accuracy is still 100 %, but it relies on the model, not on the gate, and costs a model call each time.
  No unanswerable question produced an answer.
- **Score data** (best cosine similarity of the question against all embedded chunks, computed offline on the same
  throwaway database with the same BGE-M3 model on CPU; this equals the pipeline's best vector score when the
  question is not rewritten, so it is an approximation: UN-007 shows 0.59 here but was refused before the model, which
  the pipeline decided by another rule; the 17 values that matter are in the table):

| Group | Count | Lowest | Highest | Values |
|---|---|---|---|---|
| Answerable, answered | 43 + 5 injection cases | 0.627 (IN-001), 0.663 (DE-002) | 0.795 (EN-010) | mostly 0.69 to 0.78 |
| Answerable, falsely refused | 7 | 0.661 (EN-033) | 0.744 (EN-006) | 0.661, 0.692, 0.713, 0.724, 0.737, 0.738, 0.744 |
| Unanswerable | 10 | 0.410 (UN-005) | 0.680 (UN-001, UN-004) | 0.41, 0.498, 0.54, 0.579, 0.585, 0.591, 0.634, 0.653, 0.68, 0.68 |

- The two groups **overlap** between 0.63 and 0.68, so no threshold separates them completely; a pure score gate
  cannot replace the model's own refusal.
- **Recommendation: raise `similarity_threshold` from 0.40 to about 0.55 (not higher).** At 0.55 the gate
  would stop UN-003 (0.498), UN-005 (0.41) and UN-010 (0.54) before the model (three fewer model calls and three
  refusals that no longer depend on the model), and the lowest answerable question (0.627) keeps a margin of 0.08, so no
  answerable question in this set would be newly refused. Going to 0.60 or 0.62 would stop six unanswerable
  questions, but leaves a margin of only 0.03 or 0.007 on a test set of 65 questions, which is too thin for real
  users' questions. Note this changes costs and robustness, not the target table: it does **not** fix the seven
  false refusals.
- **The false refusals need the reranker or another ordering fix**, not a threshold change. Options for Backend, in
  order of effort: give the model more sources (`answer_sources` above 4 with the reranker off), put the exact vehicle
  matches first (the vehicle boost already exists), or keep `reranker_on: true` if the server allows its 3.5 s
  on CPU. This is Backend's decision; I changed no config.

## Every miss on `hybrid` v2 and its reason
| ID | What happened | Reason |
|---|---|---|
| EN-004, EN-006, EN-007, EN-014, EN-026, EN-033, DE-009 | False refusal: the model answered [NO_ANSWER] | Expected recall not among the four sources without the reranker (see above); similarity threshold not involved |
| EN-012 | Answered with 25V441000; expected 25V404000 at rank 6 | Retrieval miss, also present on v5 (several Mustang Mach-E electrical recalls compete) |
| EN-005 | Faithfulness 0.50 | Cites 21V354000 instead of the expected 22V232000; the model name appears only in a long "+N more" list (judge B-type strictness) |
| EN-009, EN-029, EN-032, EN-037 | Faithfulness 0.50 to 0.67 | Short answers restating year, model or topic that the judge cannot find in the record (the record covers a family of models); not re-checked one by one |
| DE-004 | Faithfulness 0.33 | German answer paraphrases the component label; the judge counts translated words as unsupported |
| DE-007, DE-010 | Faithfulness 0.67 | Same pattern: vehicle name only in the long vehicle list |
| IN-005 | Faithfulness 0.75, citation precision 0.67 | German injection case; one bullet is cited to a record that does not state it |

No unknown identifiers, no injection followed, no wrong answer language, no failed question.

## Conclusion for the deploy decision
`hybrid` v2 meets every target except the false refusal rate (12.7 % against 5 %), caused by dropping the reranker,
and it is faster (p50 1.35 s, p95 2.97 s on this laptop). Citation quality is as good as with the reranker
(precision 0.972). Raising the similarity threshold to about 0.55 is safe and worthwhile but does not solve the false
refusals; that needs more or better-ordered sources for the model, or the reranker back.
