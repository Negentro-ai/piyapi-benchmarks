#!/usr/bin/env bash
# Official LongMemEval judge over the full-500 answers (see run_full500.sh), unchanged scripts.
#
#   JUDGE_PY=/path/to/venv/bin/python judge_full500.sh [results file in out/, default lme500_4om_L.jsonl]
#
# evaluate_qa.py reads one key (OPENAI_API_KEY), and 500 gpt-4o calls (~0.4M tokens) are more than one free
# key's daily large-model pool, so the hypotheses are split in two halves, one per free-pool key, judged in
# parallel, then merged. Output: out/official_judge/<label>/ (hypotheses, both halves' judge logs, merged
# labels, metrics for all 500, the 150 never-ingested-before questions (r13_) and the 350 stored earlier).
# JUDGE_PY needs openai, numpy, backoff, tqdm.
set -euo pipefail
cd "$(dirname "$0")"
RES=${1:-lme500_4om_L.jsonl}
LABEL=${RES%.jsonl}
PY=${JUDGE_PY:?set JUDGE_PY to a python with openai numpy backoff tqdm}
EXT=../../data/external/longmemeval
REF=$(cd ../data && pwd)/longmemeval_s_cleaned.json
DIR=out/official_judge/$LABEL
mkdir -p "$DIR"

# The official scripts, exactly as downloaded from xiaowu0162/LongMemEval commit d6dc8b50.
echo "ecce9c4c79dc89d99534ac17b383a5cbb5b9f0c69ee98adaf0684742e3d95251  $EXT/evaluate_qa.py
e9283933a0cefb7a0ded7365e436ae3d1be5aac41853325e6155d83bf07607f0  $EXT/print_qa_metrics.py" | shasum -a 256 -c -
cp "$EXT/evaluate_qa.py" "$EXT/print_qa_metrics.py" "$DIR/"

python3 export_hypotheses.py "out/$RES" "$DIR/hyp.jsonl"
head -n 250 "$DIR/hyp.jsonl" > "$DIR/hyp_a.jsonl"
tail -n +251 "$DIR/hyp.jsonl" > "$DIR/hyp_b.jsonl"

set -a; . "$HOME/.config/piyapi/openai_free_pool_keys.env"; set +a
(cd "$DIR" && OPENAI_API_KEY=$OPENAI_FREE_KEY_1 "$PY" evaluate_qa.py gpt-4o hyp_a.jsonl "$REF" > judge_a.log 2>&1) &
A=$!
(cd "$DIR" && OPENAI_API_KEY=$OPENAI_FREE_KEY_2 "$PY" evaluate_qa.py gpt-4o hyp_b.jsonl "$REF" > judge_b.log 2>&1) &
B=$!
wait $A || { echo "half A failed: see $DIR/judge_a.log" >&2; exit 1; }
wait $B || { echo "half B failed: see $DIR/judge_b.log" >&2; exit 1; }

cat "$DIR/hyp_a.jsonl.eval-results-gpt-4o" "$DIR/hyp_b.jsonl.eval-results-gpt-4o" > "$DIR/labels.jsonl"
n=$(wc -l < "$DIR/labels.jsonl" | tr -d ' ')
[ "$n" = 500 ] || { echo "only $n of 500 judged; see the judge logs" >&2; exit 1; }

# Subsets by namespace prefix: r13_ = the 150 ingested for this run (never seen by tuning or scoring).
python3 - "$DIR" <<'EOF'
import json, sys
d = sys.argv[1]
m = json.load(open('out/full500_prefix_map.json'))
rows = [l for l in open(f'{d}/labels.jsonl')]
for name, keep in (('untouched150', lambda p: p == 'r13_'), ('stored350', lambda p: p != 'r13_')):
    with open(f'{d}/labels_{name}.jsonl', 'w') as f:
        f.writelines(l for l in rows if keep(m[json.loads(l)['question_id']]))
EOF
for s in labels labels_untouched150 labels_stored350; do
  echo "=== $s"
  (cd "$DIR" && "$PY" print_qa_metrics.py "$s.jsonl" "$REF")
done 2>&1 | tee "$DIR/metrics.txt"
