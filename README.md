# PiyAPI benchmarks: every question, every answer, every verdict

The question-by-question files behind PiyAPI's published memory benchmark results, with scripts that recompute every
score and checksums for every file. PiyAPI is the memory layer for AI agents by [Negentro](https://www.negentro.tech).

**84.1% on BEAM-1M** · **80.5% on BEAM-10M** · **93.6% on LongMemEval-S** · **99.4% recall@10** ·
**96.0% on LoCoMo** · **97% fewer tokens than the full history**

Full method and every caveat: [PiyAPI benchmark results, version 1.1 (PDF)](https://www.negentro.tech/reports/piyapi-benchmark-results-2026-11.pdf) ·
[negentro.tech/research](https://www.negentro.tech/research)

## Results and where their files are

| Benchmark (questions) | PiyAPI | Compared with | Margin | Files |
| --- | --- | --- | --- | --- |
| BEAM-1M (700) | **84.1%** passed | mem0 70.1% | **+14.0 points** | [`2026-11-18_vendor_parity`](2026-11-18_vendor_parity) |
| BEAM-10M (200) | **80.5%** passed | mem0 50.5% | **+30.0 points** | [`2026-11-18_vendor_parity`](2026-11-18_vendor_parity) |
| BEAM-1M, memory against memory (500) | **397** passed | past.dev's published retrieval 359 | **+38 questions** | [`2026-10-24_beam_memory_vs_memory`](2026-10-24_beam_memory_vs_memory) |
| LongMemEval-S (500) | **468 (93.6%)**, 4.1k tokens per read | Mastra 468, about 30k tokens | **same score, 7× less context** | [`2026-11-28_longmemeval_s_routed`](2026-11-28_longmemeval_s_routed) |
| LongMemEval-S, one read (500) | 457 (91.4%), 3.8k tokens | | | [`2026-10-26_longmemeval_s_full500`](2026-10-26_longmemeval_s_full500) |
| LoCoMo (1,540; 1,441 correctly keyed) | **96.0%** on the correctly keyed questions at depth 50 | mem0's own answers 93.3% | **+2.6 points** | [`2026-11-18_vendor_parity`](2026-11-18_vendor_parity) |
| ConvoMem (2,843) | **95.6%**; 99.4% of facts recalled | no vendor result published | | [`2026-11-18_vendor_parity`](2026-11-18_vendor_parity) |
| xAFS (94 to 102 of 110) | **59k** tokens per correct answer | Supermemory SMFS 359k | **6.1× fewer tokens** | [`2026-11-18_vendor_parity`](2026-11-18_vendor_parity) |

Every comparison follows the competitor's own published protocol: mem0's answer prompt, judge prompt and pass rule for
BEAM and LoCoMo, the official judge for LongMemEval, Supermemory's MemoryBench for ConvoMem. No answer hints reach any
reader. The model that read PiyAPI's context is named beside each result in the folder READMEs and in the report.

## Check the numbers

Each folder has a README, a `SHA256SUMS` file and a script that recomputes its scores from the files alone, without
calling a model:

```bash
cd 2026-11-28_longmemeval_s_routed && python3 -I scripts/route_two_read_replay.py   # 468 of 500
cd 2026-10-26_longmemeval_s_full500 && python3 -I verify.py                         # one-read runs
cd 2026-11-18_vendor_parity && python3 -I verify.py                                 # BEAM, LoCoMo, ConvoMem, xAFS
cd 2026-10-24_beam_memory_vs_memory && shasum -a 256 -c SHA256SUMS                  # then scripts/beam_mvm_summary.py
```

| Folder | Size | What it holds |
| --- | --- | --- |
| `2026-11-28_longmemeval_s_routed` | 3 MB | The two-read routing behind 468/500: every read, every gpt-5 re-read, the comparer's verdicts, every official label |
| `2026-10-26_longmemeval_s_full500` | 9 MB | The exact context PiyAPI returned for all 500 questions, every one-read answer, every official label, retrieval measures |
| `2026-11-18_vendor_parity` | 37 MB | PiyAPI on mem0's and Supermemory's benchmarks under their protocols: every question, gold answer, PiyAPI answer, verdict and the judge's reasoning, with the contexts |
| `2026-10-24_beam_memory_vs_memory` | 24 MB | PiyAPI's recall for BEAM in past.dev's published format, the prompts and judges, and every graded result |

Paths such as `reports/...` or `benchmarks/...` inside the folder READMEs refer to PiyAPI's source repository, where
these files were produced; everything needed to check a score is in this repository.

## Licences

- Scripts and prompts: MIT ([LICENSE](LICENSE)).
- Benchmark text quoted in the data files stays under each dataset's licence: LongMemEval (MIT), BEAM (CC BY-SA 4.0;
  files derived from it are shared under the same terms), LoCoMo (CC BY-NC 4.0), ConvoMem (CC BY-NC 4.0), xAFS
  (CC BY 4.0). Each folder's README says which files contain which dataset.
- Third-party scripts included unchanged (LongMemEval's official judge, mem0's and Supermemory's harness code) keep
  their own licences, noted where they appear.
