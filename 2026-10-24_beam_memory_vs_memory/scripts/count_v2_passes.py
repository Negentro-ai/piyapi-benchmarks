#!/usr/bin/env python3
"""Recount the version 2.0 memory-against-memory result (27 October 2026) from results/2026-10-27_v2.

    python3 -I scripts/count_v2_passes.py

BEAM-1M conversations 3-27, 500 questions. Claude Haiku 5.5 reads each system's retrieved items with the same prompt
and judges with the same rubric judge. Prints passes and the mean rubric score for PiyAPI and for past.dev's published
retrieval, and the per-ability passes.
"""
import collections
import json
import os
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
V2 = os.path.join(HERE, "..", "results", "2026-10-27_v2")


def rows(side):
    out = []
    for part in ("c03_14", "c15_27"):
        out += json.load(open(os.path.join(V2, f"lean_recall_r2_{side}_1m_{part}_haiku55.json")))["rows"]
    return out


for side, name in (("ours", "PiyAPI"), ("pastdev", "past.dev (published retrieval)")):
    r = rows(side)
    scores = [x["score"] for x in r if isinstance(x.get("score"), (int, float))]
    by = collections.Counter(x["cat"] for x in r if x.get("isPassed"))
    print(f"{name}: {sum(1 for x in r if x.get('isPassed'))} of {len(r)} passed, mean rubric {100 * st.mean(scores):.1f}")
    print("   ", dict(sorted(by.items())))
