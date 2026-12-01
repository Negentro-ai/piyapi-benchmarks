#!/usr/bin/env bash
# One free-pool day: gpt-5-mini (medium effort) on the 500 readerClass-large contexts, then the official judge.
# Run after the OpenAI free daily pool resets (05:30 IST). The reader stops at the first quota error (no paid
# fallback). Resumable: re-running continues where it stopped.
set -euo pipefail
cd "$(dirname "$0")"
PY=${JUDGE_PY:?set JUDGE_PY to a python with openai numpy backoff tqdm}
set -a; . "$HOME/.config/piyapi/openai_free_pool_keys.env"; set +a
OPENAI_KEYS="$OPENAI_FREE_KEY_1,$OPENAI_FREE_KEY_2" READER_MODEL=gpt-5-mini REASONING_EFFORT=medium \
  COST_CAP_USD=${COST_CAP_USD:-3.0} QPAR=6 "$PY" reread_contexts.py lme500_lg_ctx.jsonl lme500_lg_g5m_med.jsonl
n=$(wc -l < out/lme500_lg_g5m_med.jsonl | tr -d ' ')
[ "$n" = 500 ] || { echo "reader stopped at $n/500; re-run after the next pool reset"; exit 1; }
JUDGE_PY="$PY" ./judge_full500.sh lme500_lg_g5m_med.jsonl
