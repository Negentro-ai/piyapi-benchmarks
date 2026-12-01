# Verification of the released recall against the graded runs

Each recall row carries `prompt.md5 = md5(system + "\0" + user)`. The graded result files store the same hash as
`promptHash` for every question the reader answered. A match means the released memories and prompt are, byte for
byte, what that run's reader received. Counts on 24 October 2026, current code (commit `9b02d6f7`):

| Released file                                      | Graded run                                                                                                | Matches    |
| -------------------------------------------------- | --------------------------------------------------------------------------------------------------------- | ---------- |
| `piyapi_recall_beam10m.jsonl.gz` (200 rows)        | `lean_recall_ours_ourprompt_asof_haiku55.json` (Claude Haiku 5.5 reader, section 5.6)                     | 200 of 200 |
| `piyapi_recall_beam10m.jsonl.gz`                   | `lean_recall_ours_ourprompt_asof_4om_r2.json` (gpt-4o-mini reader, current code, section 5.1)             | 200 of 200 |
| `piyapi_recall_beam10m.jsonl.gz`                   | `lean_recall_ours_ourprompt_asof_4om_final.json` (gpt-4o-mini, 17 October code, replicate of section 4.4) | 90 of 200  |
| `piyapi_recall_beam10m.jsonl.gz`                   | `lean_recall_ours_ourprompt_asof_luna56_final.json` (gpt-5.6-luna, 17 October code, section 5.3)          | 90 of 200  |
| `piyapi_recall_beam1m_chats1-2.jsonl.gz` (40 rows) | `lean_recall_ours_1m_asof_haiku55.json` (section 5.7)                                                     | 40 of 40   |

The 110 non-matching 10M prompts are the questions whose context the later code changed (mostly event ordering
and summarization, where the timeline index lengthens the context); the 17 October contexts are not released.

The same check on past.dev's published files, rendered by `scripts/grade_recall.py` with the released system
prompt, matches the graded foreign runs for every question: 200 of 200 (`beam/results/10m/results.jsonl` against
`lean_recall_pastdev_recall_ourprompt_haiku55.json`) and 40 of the 40 graded (`beam/results/1m/results.jsonl`,
700 rows, against `lean_recall_pastdev_recall_1m_haiku55.json`). So the grader's rendering is byte-identical to the
harness that produced the document's numbers.

The build is deterministic: two independent no-model rebuilds on the same code produced identical prompts for every
question (first 176 and 36 rows, then the full 200 and 40).

Re-check at any time:

```bash
python3 scripts/grade_recall.py recall/piyapi_recall_beam10m.jsonl.gz --dry-run \
  --verify-against results/lean_recall_ours_ourprompt_asof_haiku55.json
```
