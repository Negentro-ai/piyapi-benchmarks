#!/bin/bash
# The paid stages of the vendor-parity runs, in order (each resumable through claude_guard's cache and ledger).
# Caps: LoCoMo $5, ConvoMem $2 (ledgers in benchmarks/results/claude_runs/vendor_locomo and vendor_convomem).
cd "${PIYAPI_ROOT:?set PIYAPI_ROOT to the PiyAPI repository root}"
R=benchmarks/vendor_parity/retry.sh
P="python3 -u benchmarks/vendor_parity"
export PIY_BASE=http://localhost:8024
VP_CAP=2 $R $P/convomem_run.py answer product && VP_CAP=2 $R $P/convomem_run.py judge product
VP_CAP=2 $R $P/convomem_run.py answer memorybench && VP_CAP=2 $R $P/convomem_run.py judge memorybench
$P/convomem_run.py report
VP_CAP=5 $R $P/locomo_run.py answer mem0prompt && VP_CAP=5 $R $P/locomo_run.py judge mem0prompt
VP_CAP=5 $R $P/locomo_run.py answer product && VP_CAP=5 $R $P/locomo_run.py judge product
$P/locomo_run.py report
