# PiyAPI on LongMemEval-S with two-read routing: 468 of 500 (93.6%)

The files behind PiyAPI's headline LongMemEval-S result. All 500 questions, graded by the benchmark's official judge
(gpt-4o-2024-08-06, `evaluate_qa.py`).

**Policy.** gpt-5-mini reads the context PiyAPI's `/ask` returns twice: read B at low reasoning effort and read D at
minimal effort. A gold-free comparer (gpt-oss-120b, `scripts/compare_answers.py`) checks whether the two final answers
agree. Where they differ (64 questions), gpt-5 reads the question again from the larger context and its answer is used;
elsewhere read B's answer is used. The same routing ships in PiyAPI's `/ask` as an opt-in setting.

| Result | Value |
| --- | --- |
| Correct | **468 of 500 (93.6%)**, 95% bootstrap CI 91.4–95.6 |
| By category | user facts 69/70, assistant recall 56/56, preferences 27/30, multi-session 117/133, knowledge updates 75/78, temporal reasoning 124/133 |
| Abstention | 29 of 30 |
| Context per read | 4,086 tokens on average |
| Model bill | $5.21 per 1,000 questions at list price, both screening reads included |
| For comparison | Mastra's Observational Memory: 468 with gpt-5-mini and about 30k tokens per question |

## Check it

```bash
pip install numpy
python3 -I scripts/route_two_read_replay.py results.json
sha256sum -c SHA256SUMS
```

The replay calls no model. Every answer it uses already exists with an official label, so it recomputes the score
from the files below. Its last row is the policy above; the other rows are the one-read result (457), the three-read
routing (467) and the other pairs of reads, from the same files.

## Contents

| Path | What it is |
| --- | --- |
| `data/lme500_g5m_L.jsonl` | Read B: gpt-5-mini, low effort, default context. Per question: answer, input and output tokens, reader model |
| `data/lme500_g5m_min_L.jsonl` | Read D: gpt-5-mini, minimal effort, default context |
| `data/lme500_lg_g5m_med.jsonl` | Read C: gpt-5-mini, medium effort, larger context (used by the three-read policy) |
| `data/lme500_esc_g5_lg.jsonl` | gpt-5 on the 76 questions where reads B, C and D did not all agree |
| `data/route2_g5_lg_11.jsonl` | gpt-5 on the 11 questions the two-way comparison flagged outside those 76 |
| `data/agree_BCD.jsonl`, `data/agree_BD_2way.jsonl` | The comparer's verdicts: which final answers agree, per question |
| `data/official_judge/*/labels.jsonl` | The official judge's label for every answer above |
| `data/full500_prefix_map.json` | Which questions were held out during development (prefix `r13_`: the untouched 150) |
| `scripts/route_two_read_replay.py` | The replay (above) |
| `scripts/compare_answers.py` | The gold-free comparer that produced the agreement files (needs an API key for an OpenAI-compatible endpoint) |
| `results.json` | The replay's output |

The contexts these reads used are in `../2026-10-26_longmemeval_s_full500/contexts/`.

## Read with care

- The score is replayed from recorded answers rather than produced by a live `/ask` run with routing switched on.
- Every LongMemEval-S question was examined during PiyAPI's development, so these scores count as tuned. The 150
  questions held out longest score 136 of 150 under this policy.
- At 500 questions the sampling interval is about ±2.2 points, and re-judging identical answers moves a score by 1 to
  3 questions.

## Licence

Scripts: MIT (PiyAPI). The answer files quote LongMemEval-S content (Wu et al., "LongMemEval", ICLR 2025, MIT).
