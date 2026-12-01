#!/usr/bin/env python3
"""Turn an eval.py results file into the hypothesis file the official LongMemEval judge reads.

    python3 export_hypotheses.py out/lme500_4om_L.jsonl out/lme500_4om_L.hyp.jsonl [ARM]

One line per question: {"question_id": ..., "hypothesis": ...} (src/evaluation/evaluate_qa.py of
https://github.com/xiaowu0162/LongMemEval, commit d6dc8b50). ARM defaults to L (lean /ask context).
Refuses to write when a question is missing, repeated, or has an empty answer, so the judge never
grades a partial or padded file without it being noticed.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, '..', 'data', 'longmemeval_s_cleaned.json')

src, dst = sys.argv[1], sys.argv[2]
arm = sys.argv[3] if len(sys.argv) > 3 else 'L'
want = [d['question_id'] for d in json.load(open(DATA))]
rows = [json.loads(line) for line in open(src) if line.strip()]
by = {}
for r in rows:
    if r['qid'] in by:
        sys.exit(f"{r['qid']} appears twice in {src}")
    by[r['qid']] = r[arm]['answer']
missing = [q for q in want if q not in by]
empty = [q for q, a in by.items() if not (a or '').strip()]
if (missing or empty) and os.environ.get('ALLOW_PARTIAL') != '1':
    sys.exit(f'{len(missing)} missing, {len(empty)} empty answers (first: {(missing + empty)[:5]}); '
             'set ALLOW_PARTIAL=1 to export anyway')
with open(dst, 'w') as f:
    for q in want:
        if q in by:
            f.write(json.dumps({'question_id': q, 'hypothesis': by[q]}) + '\n')
print(f'wrote {sum(q in by for q in want)} hypotheses to {dst} ({len(missing)} missing, {len(empty)} empty)')
