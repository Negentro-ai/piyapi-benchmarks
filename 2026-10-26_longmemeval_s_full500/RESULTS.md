# PiyAPI on LongMemEval-S: all 500 questions, official judge

All numbers in this file are computed by `scripts/build_lme500_release.py` from the label files in `runs/`.
Grading is the benchmark's own `src/evaluation/evaluate_qa.py` (LongMemEval commit `d6dc8b50`), unchanged, with `gpt-4o-2024-08-06`.

## Scores

| Run                       | Reader                                                                                     | Contexts | All 500             | Task-averaged | Untouched 150   | Stored 350      | Abstention (30) |
| ------------------------- | ------------------------------------------------------------------------------------------ | -------- | ------------------- | ------------- | --------------- | --------------- | --------------- |
| A_gpt-4o-mini_default     | gpt-4o-mini (gpt-4o-mini-2024-07-18), temperature 0, up to 6,000 output tokens             | default  | **410/500 (82.0%)** | 84.0%         | 110/150 (73.3%) | 300/350 (85.7%) | 26/30           |
| B_gpt-5-mini-low_default  | gpt-5-mini (gpt-5-mini-2025-08-07), reasoning_effort low, up to 6,000 completion tokens    | default  | **457/500 (91.4%)** | 92.8%         | 132/150 (88.0%) | 325/350 (92.9%) | 27/30           |
| C_gpt-5-mini-medium_large | gpt-5-mini (gpt-5-mini-2025-08-07), reasoning_effort medium, up to 6,000 completion tokens | large    | **456/500 (91.2%)** | 92.7%         | 131/150 (87.3%) | 325/350 (92.9%) | 27/30           |

## By question type

| Type                      | n   | A_gpt-4o-mini_default | B_gpt-5-mini-low_default | C_gpt-5-mini-medium_large |
| ------------------------- | --- | --------------------- | ------------------------ | ------------------------- |
| single-session-user       | 70  | 68                    | 69                       | 68                        |
| single-session-assistant  | 56  | 56                    | 56                       | 56                        |
| single-session-preference | 30  | 21                    | 27                       | 27                        |
| multi-session             | 133 | 92                    | 111                      | 106                       |
| temporal-reasoning        | 133 | 102                   | 121                      | 124                       |
| knowledge-update          | 78  | 71                    | 73                       | 75                        |

## Retrieval: is all the evidence in the context? (no model)

Questions with evidence turns (479 of 500; the other 21 are abstention questions with no evidence turns, 21 of the 30 abstention questions). A question counts when every evidence turn of the dataset is found in the context the reader received.

| Contexts                                                                                           | All evidence in context | Mean evidence recall | Mean prompt tokens |
| -------------------------------------------------------------------------------------------------- | ----------------------- | -------------------- | ------------------ |
| default (POST /api/v1/ask, returnContextOnly, contextMode "lean" (the default), readerClass unset) | 464/479                 | 98.2%                | 4,474              |
| large (the same with readerClass "large" (deeper retrieval and the prompt for strong readers))     | 471/479                 | 98.8%                | 6,291              |

This is the measure the earlier "97%" figures in PiyAPI's internal reports referred to (217/223 on the tuning questions): evidence reaching the context, not answers judged correct.

## Where the best run (B_gpt-5-mini-low_default) misses

| Kind       | Count | Meaning                                               |
| ---------- | ----- | ----------------------------------------------------- |
| retrieval  | 11    | some evidence turn not in the context                 |
| reader     | 30    | all evidence in the context, answer judged wrong      |
| abstention | 2     | answered a question that has no answer in the history |

Suspected wrong gold answers among them: 3 (370a8ff4, gpt4_85da3956, 71017277); see `analysis/`.

## Free provisional judge

`openai/gpt-oss-120b` with the official prompts agrees with the official judge on 491 of 500 labels of run B (457 vs 454 correct). Used only to compare runs between official passes; every score above is the official judge.

## How the 500 split

- **Untouched 150** (`r13_` namespaces): ingested for this run; never ingested, scored or tuned on before it. They are the questions left after earlier per-type samples, so 87% are multi-session or temporal-reasoning (65 + 65) and none are preference or assistant questions: their score is not comparable to the all-500 score.
- **Stored 350**: r7–r10 (230) were used to tune retrieval; r11 (50) gave two fixes; r12 (70) were scored in an earlier token-cost study.
- All 500 questions were seen before runs B and C were chosen; settings picked after seeing misses are setting choices, not held-out results.

## What was tried and not kept

- A day-offset table that also lists today and dates mentioned in memories: 34/36 vs 34/36 duration questions (gpt-5-mini), reverted.
- Ignoring time windows in the future, a ±1/2-day margin on "N days ago", the point-in-time listing for "did I…" questions: all evidence in context 463/479 with and without them (`analysis/no_model_sweep_ab_*`), reverted.

## Caveats

- Most published LongMemEval-S rows use a gpt-4o (or larger) reader; these readers are smaller, so they are not like-for-like rows against those numbers.
- The memory layer ran on one machine against a copy of PiyAPI's benchmark database; contexts are released here, so the reader and judge steps can be re-run without PiyAPI.
