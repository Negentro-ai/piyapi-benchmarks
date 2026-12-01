#!/usr/bin/env python3
"""Check SHA256SUMS and recompute the RESULTS.md scores from the label files. Standard library only."""
import hashlib, json, os, sys
here = os.path.dirname(os.path.abspath(__file__))
bad = 0
for line in open(os.path.join(here, 'SHA256SUMS')):
    digest, path = line.rstrip('\n').split('  ', 1)
    p = os.path.join(here, path)
    if not os.path.exists(p) or hashlib.sha256(open(p, 'rb').read()).hexdigest() != digest:
        print('MISMATCH', path); bad += 1
print('checksums:', 'all match' if not bad else f'{bad} mismatched')
for run in sorted(os.listdir(os.path.join(here, 'runs'))):
    rows = [json.loads(l) for l in open(os.path.join(here, 'runs', run, 'answers.jsonl'))]
    ok = sum(r['official_label'] for r in rows)
    labels = [json.loads(l) for l in open(os.path.join(here, 'runs', run, 'official_labels.jsonl'))]
    same = sum(l['autoeval_label']['label'] for l in labels) == ok
    print(f'{run}: {ok}/{len(rows)} correct ({100 * ok / len(rows):.1f}%); labels file agrees: {same}')
sys.exit(1 if bad else 0)
