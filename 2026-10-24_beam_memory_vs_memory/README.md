# PiyAPI on BEAM: release files for "two memory systems under one reader, one prompt and one judge"

Companion files to the document of 24 October 2026 (`reports/2026-10-24_BEAM_MEMORY_VS_MEMORY_PUBLICATION_DRAFT.md`
in the PiyAPI repository). They let anyone re-run the memory-against-memory comparison with any reader and any
judge, audit every graded answer, and check that the released recall is what the graded runs read.

## Contents

| Path                                            | What it is                                                                                                                                                                                                                                                                                            |
| ----------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `recall/piyapi_recall_beam10m.jsonl.gz`         | Our recall for BEAM-10M, 200 questions: per question the memories the product's retrieval fed the reader (rank, date, text), the exact system prompt and user message, and their md5. Same shape as past.dev's published `results.jsonl`, plus the `prompt` object. Current code (commit `9b02d6f7`). |
| `recall/piyapi_recall_beam1m_chats1-2.jsonl.gz` | The same for BEAM-1M chats 1 and 2, 40 questions (the two 1M conversations the local dataset holds).                                                                                                                                                                                                  |
| `recall/VERIFICATION.md`                        | Prompt-md5 match counts between these files and the graded result files.                                                                                                                                                                                                                              |
| `prompts/lean_system_prompt.txt`                | The hint-free system prompt of comparison A, verbatim.                                                                                                                                                                                                                                                |
| `prompts/lean_conflict_rule.txt`                | Rule (7), appended to the system prompt for "have I ever" questions; the per-question system prompt is in each recall row.                                                                                                                                                                            |
| `prompts/piyapi_hints.ts`                       | Our same-fields hint prompt of comparison B (reads the annotation fields the published prompt reads).                                                                                                                                                                                                 |
| `prompts/rubric_judge_prompt.md`                | The rubric judge of comparison A (system and user templates, scoring and pass rule).                                                                                                                                                                                                                  |
| `prompts/per_item_judge_prompt.md`              | Our port of the per-item judge of the published protocol (comparison B).                                                                                                                                                                                                                              |
| `scripts/grade_recall.py`                       | Standalone grader: any recall file in either shape, any OpenAI-compatible endpoint, byte-identical prompt rendering, the rubric judge. Standard library only.                                                                                                                                         |
| `scripts/rejudge_pastdev_protocol.py`           | The per-item judge over a stored run (comparison B).                                                                                                                                                                                                                                                  |
| `scripts/beam_ordering_tau.py`                  | Event ordering scored by rank correlation, the published protocol's method.                                                                                                                                                                                                                           |
| `scripts/beam_mvm_summary.py`                   | Per-ability tables and pass overlap for two stored runs; judge agreement.                                                                                                                                                                                                                             |
| `results/*.json`                                | Every per-question result file the document cites (Appendix B): question, context size, answer, reader model, judge criterion scores, pass verdict, prompt md5.                                                                                                                                       |
| `SHA256SUMS`                                    | Checksums of every file above.                                                                                                                                                                                                                                                                        |

Not included: past.dev's published recall (`pastdotdev/benchmarks`, commit `1faac1e70fa50d92d966904358be98bb1beca0c8`,
`beam/results/10m/results.jsonl` and `beam/results/1m/results.jsonl`; fetch it from there), Exabase's published
prompt (in the same repository), the BEAM dataset (`Mohammadta/BEAM-10M`, `Mohammadta/BEAM` on Hugging Face), and
PiyAPI's retrieval code. The released recall stands in for the retrieval code exactly as past.dev's file stands in
for theirs.

## Version 2.0 files (27 October 2026)

`results/2026-10-27_v2/` holds the runs behind the version 2.0 result: on BEAM-1M conversations 3–27 (500 questions),
with Claude Haiku 5.5 reading each system's retrieved items under the same prompt and grading with the same rubric
judge, **PiyAPI passes 397 and past.dev's published retrieval 359** (mean rubric 70.3 against 64.7; +5.7 points, 95% CI
+3.1 to +8.1). `python3 -I scripts/count_v2_passes.py` recounts it from the files.

| File | What it is |
| --- | --- |
| `lean_recall_r2_ours_1m_c03_14_haiku55.json`, `lean_recall_r2_ours_1m_c15_27_haiku55.json` | PiyAPI, conversations 3–14 and 15–27 |
| `lean_recall_r2_pastdev_1m_c03_14_haiku55.json`, `lean_recall_r2_pastdev_1m_c15_27_haiku55.json` | past.dev's published retrieval, the same questions |
| `lean_recall_r3_ours_1m_listing_cap7000_haiku55.json` | PiyAPI on event ordering and summaries held to about 7k tokens of context |
| `lean_recall_pastdev_recall_ourprompt_haiku55_samerules_contra.json` | past.dev's retrieval with PiyAPI's query rules on contradiction questions |
| `lean_recall_e1_nomem_ourprompt_asof_haiku55.json`, `lean_recall_e1_nomem_exabase_asof_haiku55.json` | No-memory baselines under PiyAPI's prompt and Exabase's |

## Licence

- Scripts and prompts: MIT (PiyAPI).
- `recall/*.jsonl` and `results/*.json` contain excerpts of BEAM conversations, questions and ideal answers. BEAM's
  data is released under CC BY-SA 4.0 (Tavakoli et al., arXiv 2510.27246); these files are therefore released
  under CC BY-SA 4.0 with attribution to the BEAM authors.

## Recall file shape

One JSON object per line:

```
questionId          "1_abstention_0"  (conversation_category_index, as in past.dev's file)
conversationId      "1"
category            one of the ten BEAM abilities
question            the dataset's question text
asOf                the current date given to the reader (past.dev's reading date for that question)
goldAnswers         [the dataset's ideal answer]
recall.asOf         same date
recall.usedEvidenceTokens   estimated tokens of the whole user message (ceil(ascii/4) + non-ascii characters)
recall.results[]    {rank, memoryId, occurredAt, content, excerpt?}  the memories shown, product order
prompt.system       the exact system prompt the reader received
prompt.user         the exact user message (memories, note blocks, current date, question)
prompt.md5          md5(system + "\0" + user) = promptHash in the graded result files
steps               the retrieval steps that ran for this question
```

The user message is the product's own rendering (dated memory blocks plus the note blocks the retrieval adds:
standing instructions, timeline, stated facts, date offsets). To run a reader on these memories with a different
rendering, use `recall.results` and `--rerender` in the grader, which then renders them exactly as past.dev's items
were rendered in the document.

## Reproduce comparison A

Both recall files, one reader, one judge. gpt-4o-mini as in the document:

```bash
export OPENAI_API_KEY=...
python3 scripts/grade_recall.py recall/piyapi_recall_beam10m.jsonl.gz --out results/rerun_piyapi_4om.json \
  --questions-dir /path/to/beam/10M --model gpt-4o-mini
python3 scripts/grade_recall.py /path/to/pastdotdev/beam/results/10m/results.jsonl --out results/rerun_pastdev_4om.json \
  --questions-dir /path/to/beam/10M --model gpt-4o-mini
python3 scripts/beam_mvm_summary.py A=results/rerun_piyapi_4om.json B=results/rerun_pastdev_4om.json --name-a=PiyAPI --name-b=past.dev
```

`--questions-dir` points at the BEAM split directory with one folder per conversation holding
`probing_questions.json` (the rubric and ideal answer come from the dataset, not from the recall file). Any
OpenAI-compatible endpoint works through `--base-url`, `--api-key-env` and `--model`; add `--no-temperature` for
Claude 5 models and `--reader-extra '{"reasoning_effort":"none"}'` for gpt-5 models. `--judge-model` sets a
different judge. `--dry-run --verify-against results/<file>.json` checks the prompt md5s without a model call.

The ordering score of comparison B: `python3 scripts/beam_ordering_tau.py results/lean_recall_piyapi_hints_luna56_final8.json`.

## Two code versions

The recall files, the Haiku result files and `lean_recall_ours_ourprompt_asof_4om_r2.json` (gpt-4o-mini, section 5.1)
are on commit `9b02d6f7`. `lean_recall_ours_ourprompt_asof_4om_final.json` and the gpt-5.6-luna files are on the 17
October retrieval, before the timeline index; 90 of the 200 10M prompts are identical between the two versions.
The gpt-4o-mini cell on our side was run on both: 118 of 200 and a mean rubric of 52.5 each time, 108 passes shared.
The 17 October contexts are not released separately.

## Citation

PiyAPI, "Two memory systems on BEAM, compared with the reader, the prompt and the judge held equal",
24 October 2026. Author line and URL to be added at publication.
