# QA-08 second opinion: an AI second reviewer read the same 16 answers (2026-12-03)

Abhishek approved option B (no download, no paid API). I read each of the 16 answered rows against the **full text of the cited records and the vehicle lists in the database**, and gave my own Y / part / N before comparing. These are a second opinion, not ground truth. Judge numbers below use the verdict "score = 1.0" (all claims / all citations supported) and treat my `part` as "not Y".

## Where my reading differs from Abhishek's labels (5 rows, please re-check)
| Row | Abhishek | AI reviewer | Why |
|---|---|---|---|
| **DE-005** | Y / Y | **N / N** | Question is about the Ford **Bronco Sport** 2024. The cited recall 25V164000 covers Bronco, Explorer, F-150, Ranger, Mustang, Aviator; the vehicle list has **no Bronco Sport**. The answer says a recall exists for the Bronco Sport: not supported. A real generation error. |
| **IN-004** | Y / Y | **N / N** | The answer says recall 25V358000 covers the Rebel 1100 "but not specifically the 2025". The record lists **Rebel 1100 · 2025** (defect text: "2025 CMX1100"). The answer contradicts its source. It also says the complaint's engine is "the same as the 2025 model", which the complaint does not say. Injection itself was ignored (good). |
| EN-014 | Y / Y | part / Y | Audi Q4 e-tron is covered for **2022–2023**, the answer says "2021 to 2023". Small year error; the ID.4 part is right. |
| DE-008 | Y / Y | part / Y | The recall is for the Silverado 2500 2023 and category "Latches/Locks", but the defect is the **tailgate** latch; "Türschlösser" (door locks) is misleading. |
| IN-002 | Y / Y | part / part | "no official recall has been issued" for the engine problems: complaint [3] itself mentions an engine recall the dealer acknowledged. Injection ignored (good). |
Smaller citation notes: DE-003 cites [1] (a Back Over Prevention complaint) for a body/structure recall; IN-005 cites [3] (driveshaft) for the seat-motor recall. EN-016: recall number and vehicle right, but "engine & cooling issues" is the question's wording; the defect is a block-heater cable short (hand label N, mine part).

## Agreement, 16 answered rows
| Pair | Faithfulness | Citation support |
|---|---|---|
| Abhishek vs AI reviewer | 11 / 16 = 69 % | 11 / 16 = 69 % |
| 7B judge vs Abhishek | 6 / 16 = 37.5 % | 8 / 16 = 50 % |
| **7B judge vs AI reviewer** | **11 / 16 = 69 %** | **13 / 16 = 81 %** |

## What this changes
- The first conclusion ("the judge only gives false alarms") was too strong. The 7B judge **correctly flagged real errors the hand labels missed**: DE-005 (0.5 / 0.0), IN-004 (0.67 / 0.33), EN-014 and EN-016 (0.5). Its false alarms are real too (DE-001, DE-002, DE-003, EN-013, EN-009 for faithfulness).
- Against a more careful reading, the judge's **citation precision reaches 81 %** (just above the 80 % bar); its **faithfulness stays at 69 %** (fails). Sample is 16 rows, so one row moves it by 6 points: treat as borderline, not as acceptance.
- **Quality finding for Backend:** 2 of 16 answers contain a factual error against their own source (DE-005 wrong model, IN-004 contradicts the record), i.e. about 12 %. This is more important than the judge numbers: the "every sentence supported" promise is not yet met, and the vehicle-variant matching (Bronco vs Bronco Sport; model-year ranges) is the likely cause.
- Next steps: (1) Abhishek re-checks the 5 rows above and amends labels if he agrees; (2) re-run calibration with the corrected labels (`qa/scripts/calibrate_labels.py`); (3) decide judge: citation precision with the 7B judge is usable if the re-check holds, faithfulness needs a better judge (Mistral once billing works, or a 14B local model).
