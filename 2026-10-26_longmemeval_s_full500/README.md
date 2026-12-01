# PiyAPI on LongMemEval-S (all 500 questions): release files

Everything needed to audit or re-run the reader and judge steps of PiyAPI's LongMemEval-S evaluation: the exact context PiyAPI returned for every question, every answer, every official judge label, and the scripts. Scores and analysis: `RESULTS.md`.

## Contents

| Path                                                       | What it is                                                                                                                      |
| ---------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| `RESULTS.md`                                               | Scores (all 500, untouched 150, stored 350, per type), retrieval measures, miss analysis, caveats                               |
| `contexts/lean_default.jsonl.gz`                           | Per question: the system prompt and user message `/api/v1/ask` returned (`returnContextOnly`, lean), their md5, evidence recall |
| `contexts/lean_readerclass_large.jsonl.gz`                 | The same with `readerClass: "large"`                                                                                            |
| `runs/<run>/hypotheses.jsonl`                              | The official judge's input (`question_id`, `hypothesis`)                                                                        |
| `runs/<run>/answers.jsonl`                                 | Answers with reader model, tokens, the md5 of the context read, and the official label                                          |
| `runs/<run>/official_labels.jsonl`, `official_metrics.txt` | `evaluate_qa.py` output and `print_qa_metrics.py` for all 500, untouched 150, stored 350                                        |
| `runs/<run>/reader_tokens.json`                            | Reader tokens (where the run recorded them)                                                                                     |
| `provisional/`                                             | A free judge's labels for run B and its agreement with the official judge                                                       |
| `analysis/misses_<run>.jsonl`                              | Each miss of the best run: retrieval / reader / abstention, suspected gold issues                                               |
| `analysis/no_model_sweep_*.txt`                            | No-model retrieval measurements (all evidence in context, by type)                                                              |
| `prompts/`                                                 | The reader system prompts (per-question variants are in the context files)                                                      |
| `scripts/`                                                 | Harness (ingest, check, read, export, judge, re-read, provisional judge, retrieval sweep, this builder)                         |
| `scripts/official_longmemeval/`                            | The official `evaluate_qa.py` and `print_qa_metrics.py`, unchanged (MIT, github.com/xiaowu0162/LongMemEval at d6dc8b50)         |
| `verify.py`                                                | Checks SHA256SUMS and recomputes every score in RESULTS.md from the label files                                                 |
| `SHA256SUMS`                                               | Checksums of every file                                                                                                         |

Runs included: A_gpt-4o-mini_default, B_gpt-5-mini-low_default, C_gpt-5-mini-medium_large.

## Re-run the judge on a run

```bash
pip install openai numpy backoff tqdm
export OPENAI_API_KEY=...
cd scripts/official_longmemeval
python3 evaluate_qa.py gpt-4o ../../runs/B_gpt-5-mini-low_default/hypotheses.jsonl /path/to/longmemeval_s_cleaned.json
python3 print_qa_metrics.py ../../runs/B_gpt-5-mini-low_default/hypotheses.jsonl.eval-results-gpt-4o /path/to/longmemeval_s_cleaned.json
```

## Re-run a reader on the released contexts

Each context row holds `system_prompt` and `user_message` exactly as the reader received them. Send them as the system and user messages to any model, write `{question_id, hypothesis}` lines, and judge as above. `scripts/reread_contexts.py` does this from the harness's own files.

## Licence

- Scripts and prompts: MIT (PiyAPI). The official judge scripts: MIT (LongMemEval authors).
- Context and answer files contain LongMemEval-S text (questions, gold answers, chat histories), released by its authors (Wu et al., "LongMemEval", ICLR 2025); use them under the dataset's terms.

## Check

```bash
python3 verify.py
```
