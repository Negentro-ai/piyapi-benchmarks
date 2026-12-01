#!/usr/bin/env bash
# LongMemEval-S, all 500 questions (handoff: reports/2026-10-26_LONGMEMEVAL_FULL_500_HANDOFF.md).
#
#   run_full500.sh ingest   # ingest the 150 never-ingested questions as r13_<qid> (no LLM)
#   run_full500.sh repair   # re-post chunks missing from earlier namespaces (ingest_check.py --repair)
#   run_full500.sh check    # read-only: every namespace holds every chunk
#   run_full500.sh read     # gpt-4o-mini reader on the lean /ask context, all 500, answers saved per question
#
# Server: the `lme-full` entry of .claude/launch.json (port 8017, database piyapi_lme_full, a copy of
# piyapi_db; provider keys blanked, workers, scheduler and graph worker off). Never point this at piyapi_db.
# Questions and namespace prefixes: out/full500_prefix_map.json (r7_ ... r12_ already stored, r13_ new).
# The reader uses the free OpenAI pool keys in ~/.config/piyapi/openai_free_pool_keys.env (outside the repo).
# Grading is done afterwards by the benchmark's own evaluate_qa.py (export_hypotheses.py makes its input).
set -euo pipefail
cd "$(dirname "$0")"
ROOT=../../..
export PIY_BASE=${PIY_BASE:-http://localhost:8017}
DATABASE_URL="$(grep '^DATABASE_URL=' "$ROOT/.env" | cut -d= -f2- | sed 's#/piyapi_db?#/piyapi_lme_full?#')"
case "$DATABASE_URL" in *'/piyapi_lme_full?'*) ;; *) echo "refusing: database is not piyapi_lme_full" >&2; exit 1 ;; esac
export DATABASE_URL
curl -sf -m 5 "$PIY_BASE/health" >/dev/null || { echo "server at $PIY_BASE is not up" >&2; exit 1; }
export PREFIX_MAP=out/full500_prefix_map.json

prefix_qids() {  # comma list of the questions stored under prefix $1
  python3 -c "import json,sys;m=json.load(open('$PREFIX_MAP'));print(','.join(q for q,p in m.items() if p==sys.argv[1]))" "$1"
}

case "${1:-}" in
  ingest)
    # NO_LLM: ingest, then a context-only /ask for recall; no reader or judge calls.
    QIDS_FILE=${QIDS_FILE:-out/new150_qids.json} NO_LLM=1 ARMS=L SKIP_FULL=1 RESULTS=lme500_ingest_r13.jsonl QPAR=${QPAR:-3} \
      python3 eval.py run
    ;;
  repair | check)
    for p in r7_ r8_ r9_ r10_ r11_ r12_ r13_; do
      echo "== $p"
      QIDS=$(prefix_qids "$p") NS_PREFIX=$p python3 ingest_check.py $([ "$1" = repair ] && echo --repair) | grep -v ': OK$' || true
    done
    ;;
  read)
    set -a; . "$HOME/.config/piyapi/openai_free_pool_keys.env"; set +a
    # EVAL_ALLOW_PAID only lifts the harness's name check (gpt-4o-mini is not in its free-model pattern):
    # these keys draw on the free daily pool, and each organisation has an enforced spend limit.
    BASETEN_BASE_URL=https://api.openai.com/v1 BASETEN_API_KEYS="$OPENAI_FREE_KEY_1,$OPENAI_FREE_KEY_2" \
      EVAL_READER=baseten:gpt-4o-mini EVAL_ALLOW_PAID=1 SKIP_JUDGE=1 SKIP_FULL=1 ARMS=L \
      NO_INGEST=1 INGEST_VERIFY=${INGEST_VERIFY:-1} QIDS_FILE=${QIDS_FILE:-out/full500_qids.json} RESULTS=${RESULTS:-lme500_4om_L.jsonl} \
      QPAR=${QPAR:-3} python3 eval.py run
    ;;
  *) sed -n 2,13p "$0"; exit 2 ;;
esac
