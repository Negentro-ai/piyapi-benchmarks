# PiyAPI on mem0's and Supermemory's benchmarks, under their own protocols (release 2026-11-18)

This folder holds everything needed to check the numbers in RESULTS.md: every question, the gold answer, PiyAPI's
answer, the verdict and the judge's own words, for every benchmark and arm; the contexts PiyAPI gave each reader; the
scripts that produced them; and checksums. `python3 verify.py` checks the files and recomputes every result.

## What was run

Every benchmark either vendor publishes a result on, run the vendor's way. The answer prompts, judge prompts and
scoring are taken from their public code: mem0 `github.com/mem0ai/memory-benchmarks` at commit 4b61c5d (Apache-2.0), and
Supermemory `github.com/supermemoryai/memorybench` at commit 063b86b (MIT).

| Benchmark     | Questions                                        | Protocol                                                                                                                                 |
| ------------- | ------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------- |
| LoCoMo-10     | 1,540 (categories 1-4)                           | mem0: their 7-step answer prompt, text after `ANSWER:`, their lenient judge. Also the original mem0 paper harness (MemoryBench's LoCoMo) |
| LongMemEval-S | 500                                              | mem0: their answer prompt and single yes/no judge                                                                                        |
| BEAM-1M       | 700 (35 conversations)                           | mem0: their answer prompt; each rubric item judged 0 / 0.5 / 1; a question's score is the mean, pass at >= 0.5                           |
| BEAM-10M      | 200 (10 conversations)                           | as BEAM-1M                                                                                                                               |
| ConvoMem      | 2,843 (MemoryBench's six files) and a 300 sample | MemoryBench: its default answer prompt and type-specific judges (abstention, changing, preference, default)                              |
| xAFS          | 94 of 110 (dp_001-011)                           | Supermemory's dataset; answer and judge prompts of PiyAPI's xAFS harness (Supermemory's agent setup, SMFS, was not reproduced)           |

Arms: **vendor prompt** puts PiyAPI's memories where the vendor's answer prompt puts its own; **PiyAPI prompt** is the
system prompt and user message PiyAPI's `/ask` returns, unchanged. Both are judged with the vendor's judge.

## Models

- Readers: Claude Haiku 5.5 for every arm, and Claude Sonnet 5.5 for the arms marked `_sonnet`.
- Judge: Claude Haiku 5.5 for every arm. Calls went through `scripts/claude_guard.py` (Batch API, cached, cost-capped).
- **mem0 used gpt-5 as answerer and judge.** No arm here matches that reader, so a gap against mem0 is partly the
  reader. Sonnet 5.5 is the closest Claude reader. Sonnet refused mem0's LongMemEval prompt (100 of 100 refusals),
  which orders it to write out its thinking, so the LongMemEval Sonnet arm uses PiyAPI's prompt.

## How PiyAPI was set up

- LoCoMo, ConvoMem and LongMemEval go through the product API. Conversations are posted to a local PiyAPI server with
  `POST /api/v1/memories`: two turns per memory plus the previous turn, with session dates as event times; ConvoMem,
  which has no dates, gets consecutive days. Contexts come from `POST /api/v1/ask` with `returnContextOnly` in lean
  mode.
- LongMemEval uses the saved contexts of PiyAPI's final configuration, 12 Nov.
- BEAM uses the product's own context builder, run by `benchmarks/harness/beam_lean_recall.ts`. That harness keeps the
  builder and the vector leg and replaces the keyword leg with an in-memory BM25.
- Local embeddings: bge-small.
- Reference dates: the last session's date for LoCoMo (as mem0 does), and the dataset's question date for LongMemEval.
- Answers that stopped at their token budget were asked again with 12,000 tokens. Re-asked rows are marked
  `re_asked_after_token_limit`.

## Comparability: read before quoting a number

- **Reader:** the vendor prompts and judges match, the reader does not (see Models).
- **mem0's own numbers:** their README is above their own per-question files for LoCoMo (1,425 vs 1,410 of 1,540) and
  LongMemEval (472 vs 467 of 500). Their BEAM files match the README. Their LoCoMo file also says 156 of its answers
  were merged from a re-run of selected questions.
- **Lenient judges:** mem0's LoCoMo judge accepts one correct item of a list, dates within 14 days and durations
  within 50%. Their LongMemEval judge is told to "lean toward yes". Numbers here use those judges, so they sit above
  what the official judges give.
- **Judge self-contradictions (LongMemEval):** the Haiku judge sometimes ends with "no" after a closing summary that
  says the answer matches (22 rows across three arms, never the reverse). Such verdicts are asked again once with the
  same prompt and more thinking; a row marked `rejudged` keeps the first verdict in `first_correct` and
  `first_judge_raw`. `judge_consistency.py` lists them.
- **Unpublished vendor numbers:** Supermemory publishes no LoCoMo or ConvoMem number. Its LongMemEval figure (97%) is
  retrieval recall@20, not answer accuracy.
- **xAFS:** Supermemory's xAFS number (81% on 110 questions) comes from its own agent over files. This release has 94
  questions; the other 16 need more disk than the test machine had.

## Files

- `RESULTS.md`: every arm's result, with a 95% Wilson interval.
- `per_question/<benchmark>/<arm>.jsonl.gz` (gzip): one line per question: id, category or type, question, gold answer (a rubric
  for BEAM), PiyAPI's answer, and the verdict (`correct`, or BEAM's `score` and `pass` with each rubric item's score).
  The judge's text is included.
- `contexts/`: what PiyAPI retrieved and packed for each reader (gzip, one JSON line per question).
- `scripts/`: the harness as run. `claude_guard.py` holds the guard; each runner's docstring has its commands. The
  vendors' files the runners read (prompts, judges, scoring) are in the PiyAPI repository under
  `benchmarks/vendor_parity/upstream_mem0/` and `upstream_supermemory/`, byte-identical to the commits above, with their
  licences (Apache-2.0 and MIT) and a provenance note.
- `SHA256SUMS` and `verify.py`.

## Licences of the data in this folder

The question and answer text in `per_question/` and `contexts/` comes from these datasets, under their licences:

- LoCoMo (Snap Research): CC BY-NC 4.0.
- LongMemEval (Wu et al.): MIT.
- BEAM (Tavakoli et al.): CC BY-SA 4.0; files derived from it are shared under the same terms.
- ConvoMem (Salesforce AI Research): CC BY-NC 4.0.
- xAFS (Supermemory): CC BY 4.0.

They are included for audit, as the vendors include them in their own per-question results.
