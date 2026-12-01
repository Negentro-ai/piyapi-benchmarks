#!/bin/bash
# After pipelines 1-5: repair answers cut off at max_tokens, re-judge what the first judge settings left empty or what
# was judged before the low-effort judge settings (ConvoMem product, xAFS round19), then write every summary.
cd "${PIYAPI_ROOT:?set PIYAPI_ROOT to the PiyAPI repository root}"
W=benchmarks/vendor_parity/work
for p in paid_stages paid_stages2 paid_stages3 paid_stages4 paid_stages5; do
  pid=$(cat $W/$p.pid); while kill -0 $pid 2>/dev/null; do sleep 30; done
done
R=benchmarks/vendor_parity/retry.sh; V=benchmarks/vendor_parity; D="python3 $V/drop_repaired.py"
rm -f $V/results/convomem/judged_product.jsonl $V/results/xafs/judged_round19.jsonl
for arm in product memorybench; do VP_CAP=2 $R python3 -u $V/convomem_run.py answer $arm
  $D $V/results/convomem/answers_$arm.jsonl $V/results/convomem/judged_$arm.jsonl qid; VP_CAP=2 $R python3 -u $V/convomem_run.py judge $arm; done
for arm in mem0prompt product paper; do VP_CAP=8 $R python3 -u $V/locomo_run.py answer $arm
  $D $V/results/locomo/answers_$arm.jsonl $V/results/locomo/judged_$arm.jsonl qid; VP_CAP=8 $R python3 -u $V/locomo_run.py judge $arm; done
for arm in mem0prompt product; do VP_CAP=3 $R python3 -u $V/lme_run.py answer $arm
  $D $V/results/longmemeval/answers_$arm.jsonl $V/results/longmemeval/judged_$arm.jsonl qid; VP_CAP=3 $R python3 -u $V/lme_run.py judge $arm
  for s in 10M 1M; do VP_CAP=4 $R python3 -u $V/beam_run.py $s answer $arm
    $D $V/results/beam/${s}_answers_$arm.jsonl $V/results/beam/${s}_judged_$arm.jsonl questionId; VP_CAP=4 $R python3 -u $V/beam_run.py $s judge $arm; done; done
for arm in round19 oracle round2; do VP_CAP=2 $R python3 -u $V/xafs_run.py answer $arm
  $D $V/results/xafs/answers_$arm.jsonl $V/results/xafs/judged_$arm.jsonl dp,id; VP_CAP=2 $R python3 -u $V/xafs_run.py judge $arm; done
python3 $V/convomem_run.py report; python3 $V/locomo_run.py report; python3 $V/lme_run.py report
python3 $V/beam_run.py 10M report; python3 $V/beam_run.py 1M report; python3 $V/xafs_run.py report
echo "== finalize done $(date)"
