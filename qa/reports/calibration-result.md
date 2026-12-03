# QA-08 calibration result (2026-12-03)

Hand labels: Abhishek, `calibration-20-v3.xlsx` (20 rows, 16 answers + 4 refusals). Judge: local Ollama qwen2.5:7b-instruct, temperature 0, judging against the **full record text** and **repaired UTF-8** answers (so the old garbled-German bug is not a factor). Run: `run-20261203-103435-51790e81` (v4, temperature 0). Script: `qa/scripts/calibrate_labels.py`; per-row numbers in `calibration-result.json`. Judge verdict = every claim (or every citation) supported, i.e. score 1.0.

| Question | Agreement with hand labels | Needed (FR-EVAL-05) | Result |
|---|---|---|---|
| Faithfulness | 6 of 16 = **37.5 %** | 80 % | **Not accepted** |
| Citation support | 8 of 16 = **50 %** | 80 % | **Not accepted** |

## What it shows
- The hand labels are Y almost everywhere (faithful 15 Y / 1 N; citations 16 Y). The judge calls many of those answers unsupported (e.g. DE-001 faithfulness 0.0, DE-008 0.0 and citation 0.0, IN-005 citation 0.12). So the judge produces **false alarms**, not missed errors: its faithfulness 0.75 and citation precision 0.76 understate real quality. The one hand "N" (EN-016, mixed make/model) is also a judge disagreement on citations.
- It is worst on German (all 5 German answers disagree on faithfulness) but also fails on English (EN-009, EN-013, EN-014).
- Caveat: with a single negative label this sample cannot say whether the judge would catch real errors. A second labelled batch containing known-bad answers (invented numbers, wrong vehicle) would test that.
- **Decision needed:** the 7B self-judge cannot be used for the judge-based targets (faithfulness ≥ 0.85, citation precision ≥ 0.90). Options: (a) the planned Mistral judge (paid, not approved; 65 questions would cost a few cents, see eval report estimate EUR 0.26 per run), (b) a larger local model if the GPU allows, (c) report these two metrics as "not measurable locally" and rely on the hand-labelled sample (15 of 16 faithful, 16 of 16 cited correctly = the real quality signal so far).

## Product feedback from the notes (not judge related)
1. Answers are often too thin: they say that a recall exists but not what the defect, cause or remedy is (EN-003 consequence only; DE-001, DE-002, DE-003, DE-007 "Ja, es gibt einen Rückruf" with no explanation).
2. Mention the recall number/name in the answer text (DE-005, EN-026, DE-001).
3. Offer a "read more" link or chip to the original record; excerpts from the data.
4. DE-009 (false refusal): the template refusal does not fit; a "no data available" wording suits better.
5. EN-016: the question was about one specific car; the answer drifted to other makes (hand label N).
These are generation-prompt and UI items for Backend / Frontend (dormant): reported to the lead.

## Final labels (2026-12-03, after the second opinion)
Abhishek accepted two corrections (DE-005 and IN-004 become N / N) and chose to ignore the three smaller points (EN-014 Audi years, DE-008 tailgate wording, IN-002 engine-recall remark). File: `calibration-20-final.xlsx`; result: `calibration-result-final.json`.

| Question | Local 7B judge vs final labels | Needed | Result |
|---|---|---|---|
| Faithfulness | 8 of 16 = 50 % | 80 % | Not accepted |
| Citation support | 10 of 16 = 62.5 % | 80 % | Not accepted |

**Decision:** the local 7B judge is not accepted for the two judge-based targets (faithfulness ≥ 0.85, citation precision ≥ 0.90). They are reported as **not measurable locally** (option 3). Quality is shown by the exact-check targets (all met) and by the hand-labelled sample: 14 of 16 answers fully faithful against their sources after review, 2 with a real error (DE-005, IN-004). A paid Mistral judge stays available in the code (`MistralJudge`, cap EUR 1); the key is set but the account returns 402 until API billing is configured. Re-run `calibrate_labels.py --judge mistral` then.
