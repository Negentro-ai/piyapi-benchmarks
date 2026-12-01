# Results (generated from per_question/ by build_release.py; verify.py recomputes them)

Judge for every arm: claude-haiku-5-5 (the vendors used gpt-5 for mem0's protocols). 95% Wilson intervals.

| Benchmark | Arm | Reader | Protocol | Result |
| --- | --- | --- | --- | --- |
| locomo | mem0prompt | claude-haiku-5-5 | mem0 answer prompt + mem0 judge | 1371/1540 = 89.0% (87.4-90.5) |
| locomo | product | claude-haiku-5-5 | PiyAPI prompt + mem0 judge | 1328/1540 = 86.2% (84.4-87.9) |
| locomo | paper | claude-haiku-5-5 | mem0 paper harness (MemoryBench LoCoMo) prompt + J judge | 1181/1540 = 76.7% (74.5-78.7) |
| locomo | mem0prompt_sonnet | claude-sonnet-5-5 | mem0 answer prompt + mem0 judge | 1401/1540 = 91.0% (89.4-92.3) |
| locomo | product_named_off | claude-haiku-5-5 | PiyAPI prompt + mem0 judge; LEAN_NAMED_SPEAKER_UNITS=off | 1328/1540 = 86.2% (84.4-87.9) |
| locomo | product_named_on | claude-haiku-5-5 | PiyAPI prompt + mem0 judge; LEAN_NAMED_SPEAKER_UNITS on | 1327/1540 = 86.2% (84.4-87.8) |
| longmemeval | mem0prompt | claude-haiku-5-5 | mem0 answer prompt + mem0 judge | 455/500 = 91.0% (88.2-93.2) |
| longmemeval | product | claude-haiku-5-5 | PiyAPI prompt + mem0 judge | 456/500 = 91.2% (88.4-93.4) |
| longmemeval | product_sonnet | claude-sonnet-5-5 | PiyAPI prompt + mem0 judge | 456/500 = 91.2% (88.4-93.4) |
| beam_1M | mem0prompt | claude-haiku-5-5 | mem0 answer prompt + mem0 rubric judge | pass 552/700 = 78.9% (75.7-81.7), mean score 0.696 |
| beam_1M | product | claude-haiku-5-5 | PiyAPI prompt + mem0 rubric judge | pass 553/700 = 79.0% (75.8-81.9), mean score 0.695 |
| beam_1M | mem0prompt_sonnet | claude-sonnet-5-5 | mem0 answer prompt + mem0 rubric judge | pass 589/700 = 84.1% (81.3-86.7), mean score 0.749 |
| beam_10M | mem0prompt | claude-haiku-5-5 | mem0 answer prompt + mem0 rubric judge | pass 148/200 = 74.0% (67.5-79.6), mean score 0.653 |
| beam_10M | product | claude-haiku-5-5 | PiyAPI prompt + mem0 rubric judge | pass 159/200 = 79.5% (73.4-84.5), mean score 0.648 |
| beam_10M | mem0prompt_sonnet | claude-sonnet-5-5 | mem0 answer prompt + mem0 rubric judge | pass 161/200 = 80.5% (74.5-85.4), mean score 0.689 |
| convomem | product | claude-haiku-5-5 | PiyAPI prompt + MemoryBench judges (300 sample) | 289/300 = 96.3% (93.6-97.9) |
| convomem | memorybench | claude-haiku-5-5 | MemoryBench answer prompt + judges (300 sample) | 283/300 = 94.3% (91.1-96.4) |
| convomem | memorybench_sonnet | claude-sonnet-5-5 | MemoryBench answer prompt + judges (300 sample) | 284/300 = 94.7% (91.5-96.7) |
| convomem_full | product | claude-haiku-5-5 | PiyAPI prompt + MemoryBench judges (all 2,843) | 2717/2843 = 95.6% (94.7-96.3) |
| xafs | round19 | claude-haiku-5-5 | PiyAPI prompt (round 19 code) + xAFS judge | 60/94 = 63.8% (53.8-72.8) |
| xafs | round2 | claude-haiku-5-5 | PiyAPI prompt (round 2 code) + xAFS judge | 52/94 = 55.3% (45.3-65.0) |
| xafs | oracle | claude-haiku-5-5 | gold files only + xAFS judge | 63/94 = 67.0% (57.0-75.7) |
| xafs | round19_sonnet | claude-sonnet-5-5 | PiyAPI prompt (round 19 code) + xAFS judge | 63/94 = 67.0% (57.0-75.7) |
| xafs | oracle_sonnet | claude-sonnet-5-5 | gold files only + xAFS judge | 65/93 = 69.9% (59.9-78.3) |

Not in this release yet:

- convomem_full / memorybench (claude-haiku-5-5, MemoryBench answer prompt + judges (all 2,843)): answered, not judged yet.
