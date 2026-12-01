#!/usr/bin/env python3
"""Check SHA256SUMS and recompute every result in RESULTS.md from the per-question files. Standard library only.
Usage: python3 verify.py   (exit 1 on a checksum mismatch or a result that differs from RESULTS.md)"""
import gzip
import hashlib
import json
import os
import statistics
import sys

here = os.path.dirname(os.path.abspath(__file__))
bad = 0
for line in open(os.path.join(here, "SHA256SUMS")):
    digest, path = line.rstrip("\n").split("  ", 1)
    p = os.path.join(here, path)
    if not os.path.exists(p) or hashlib.sha256(open(p, "rb").read()).hexdigest() != digest:
        print("MISMATCH", path)
        bad += 1
print("checksums:", "all match" if not bad else f"{bad} mismatched")
results = open(os.path.join(here, "RESULTS.md")).read()
pq = os.path.join(here, "per_question")
for bench in sorted(os.listdir(pq)):
    for f in sorted(os.listdir(os.path.join(pq, bench))):
        rows = [json.loads(l) for l in gzip.open(os.path.join(pq, bench, f), "rt", encoding="utf-8")]
        arm = f[: -len(".jsonl.gz")]
        if bench.startswith("beam_"):
            ok = [r for r in rows if r.get("score") is not None]
            k = sum(1 for r in ok if r["pass"])
            mean = statistics.mean(r["score"] for r in ok)
            # A question's score is the mean of its rubric items (mem0's protocol); check it from the items.
            recomputed = all(abs(statistics.mean(x["score"] for x in r["rubric_scores"] if x["score"] is not None) - r["score"]) < 1e-3
                             for r in ok if r["rubric_scores"])
            text = f"pass {k}/{len(ok)}"
            note = f"mean {mean:.3f}; question scores match their rubric items: {recomputed}"
            bad += 0 if recomputed else 1
        else:
            ok = [r for r in rows if r.get("correct") is not None]
            k = sum(1 for r in ok if r["correct"])
            text = f"{k}/{len(ok)}"
            note = ""
        listed = f"| {bench} | {arm} |" in results and text in results.split(f"| {bench} | {arm} |", 1)[1].split("\n", 1)[0]
        bad += 0 if listed else 1
        print(f"{bench:14} {arm:20} {text:14} {'matches RESULTS.md' if listed else 'DIFFERS from RESULTS.md'} {note}")
sys.exit(1 if bad else 0)
