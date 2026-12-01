#!/bin/bash
# Sonnet "complete all" in parallel (owner: everything within an hour). One ledger, hard $50 cap (owner raised it from $40, 23:49 UTC); local token estimates
# (CLAUDE_GUARD_ESTIMATE_TOKENS) instead of the rate-limited count endpoint; Sonnet answers in batches of 200 with a
# 1,500-token budget (answers stopping at it are re-asked with 12,000); Haiku judges in one batch each; a batch with
# >10% refusals stops its benchmark.
cd "${PIYAPI_ROOT:?set PIYAPI_ROOT to the PiyAPI repository root}"
V=benchmarks/vendor_parity; W=$V/work; R=$V/retry.sh
export VP_READER=claude-sonnet-5-5 VP_ANSWER_MAX_TOKENS=1500 VP_GUARD=vendor_sonnet VP_CAP=50 VP_BATCH_CHUNK=200 CLAUDE_GUARD_ESTIMATE_TOKENS=1
( python3 -u $V/locomo_run.py answer mem0prompt_sonnet && VP_BATCH_CHUNK=0 $R python3 -u $V/locomo_run.py judge mem0prompt_sonnet ) > $W/par_locomo.log 2>&1 &
( python3 -u $V/lme_run.py answer product_sonnet && VP_BATCH_CHUNK=0 $R python3 -u $V/lme_run.py judge product_sonnet ) > $W/par_lme.log 2>&1 &
( python3 -u $V/beam_run.py 10M answer mem0prompt_sonnet && VP_BATCH_CHUNK=0 $R python3 -u $V/beam_run.py 10M judge mem0prompt_sonnet ) > $W/par_beam10m.log 2>&1 &
( python3 -u $V/beam_run.py 1M answer mem0prompt_sonnet && VP_BATCH_CHUNK=0 $R python3 -u $V/beam_run.py 1M judge mem0prompt_sonnet ) > $W/par_beam1m.log 2>&1 &
( python3 -u $V/convomem_run.py answer memorybench_sonnet && VP_BATCH_CHUNK=0 $R python3 -u $V/convomem_run.py judge memorybench_sonnet ) > $W/par_convomem.log 2>&1 &
( for arm in round19_sonnet oracle_sonnet; do python3 -u $V/xafs_run.py answer $arm && VP_BATCH_CHUNK=0 $R python3 -u $V/xafs_run.py judge $arm; done ) > $W/par_xafs.log 2>&1 &
wait
for x in locomo_run.py lme_run.py convomem_run.py xafs_run.py; do python3 $V/$x report > /dev/null 2>&1; done
python3 $V/beam_run.py 10M report > /dev/null 2>&1; python3 $V/beam_run.py 1M report > /dev/null 2>&1
python3 benchmarks/harness/claude_guard.py spent benchmarks/results/claude_runs/vendor_sonnet
echo "== parallel sonnet done $(date)"
