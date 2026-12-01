"""LongMemEval-S: evidence turns in context against /ask depth (no model calls).

Sends the final configuration's context-only /ask ("Today is <question date>. <question>", lean, noCache) with each
arm's options to a server on the piyapi_lme_full copy (launch entry lme-full-vp), saves the contexts to
work/lme_depth/<arm>.jsonl, and counts per question type how many questions have every evidence turn (user turns
marked has_answer) in the context. A turn counts as present when at least half of its 80-character pieces are found,
after the packer's resolved-date notes ("last week [≈2023-03-01]") are removed. Abstention questions are left out.

  PIY_BASE=http://localhost:8019 ARMS=default,k30,k50 python3 benchmarks/vendor_parity/lme_depth_sweep.py
  REPORT_ONLY=1   TYPES=multi-session,temporal-reasoning
"""
import json
import os
import re
import statistics
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, read_jsonl, write_jsonl  # noqa: E402
from locomo_depth_sweep import DATE_NOTE, arm_options  # noqa: E402

import requests  # noqa: E402

HERE = Path(__file__).resolve().parent
LME = ROOT / "benchmarks/longmemeval"
OUT = LME / "live_cost_eval/out"
WORK = HERE / "work/lme_depth"
WORK.mkdir(parents=True, exist_ok=True)
BASE = os.environ.get("PIY_BASE", "http://localhost:8019")
norm = lambda x: re.sub(r"\s+", " ", x.lower()).strip()


def questions():
    data = json.load(open(LME / "data/longmemeval_s_cleaned.json"))
    types = [t for t in os.environ.get("TYPES", "").split(",") if t]
    return [q for q in data if not q["question_id"].endswith("_abs") and (not types or q["question_type"] in types)]


def evidence_all(q, text):
    ctx = norm(DATE_NOTE.sub("", text or ""))
    ev = [t["content"] for s in q["haystack_sessions"] for t in s if t.get("has_answer") and t["role"] == "user"]
    if not ev:
        return None
    for t in ev:
        n = norm(t)
        segs = [n[i:i + 80] for i in range(0, max(1, len(n) - 80), 80)] or [n]
        if sum(s in ctx for s in segs) / len(segs) < 0.5:
            return False
    return True


def fetch(arm, qs):
    key = json.load(open(OUT / "key.json"))["key"]
    prefix = json.load(open(OUT / "full500_prefix_map.json"))
    path = WORK / f"{arm}.jsonl"
    done = {r["qid"]: r for r in read_jsonl(path)} if path.exists() else {}
    opts = arm_options(arm)

    def one(q):
        m = re.match(r"(\d{4})/(\d{2})/(\d{2})", q["question_date"])
        query = (f"Today is {m.group(1)}-{m.group(2)}-{m.group(3)}. " if m else "") + q["question"]
        ns = prefix[q["question_id"]] + q["question_id"]
        for _ in range(3):
            r = requests.post(BASE + "/api/v1/ask", timeout=300, headers={"Authorization": f"Bearer {key}"},
                              json={"query": query, "namespace": ns, "returnContextOnly": True, "skipPhiSanitization": True,
                                    "noCache": True, "contextMode": "lean", **opts})
            if r.status_code == 200:
                b = r.json()
                return {"qid": q["question_id"], "type": q["question_type"], "system": b.get("systemPrompt"),
                        "user": b.get("userMessage")}
            time.sleep(3)
        return None

    todo = [q for q in qs if q["question_id"] not in done]
    rows = list(done.values())
    with ThreadPoolExecutor(int(os.environ.get("QPAR", 2))) as ex:
        rows += [r for r in ex.map(one, todo) if r]
    write_jsonl(path, rows)


def main():
    qs = questions()
    for arm in os.environ.get("ARMS", "default,k30,k50").split(","):
        if not os.environ.get("REPORT_ONLY"):
            t0 = time.time()
            fetch(arm, qs)
            print(f"{arm}: fetched in {time.time() - t0:.0f}s", flush=True)
        rows = {r["qid"]: r for r in read_jsonl(WORK / f"{arm}.jsonl")}
        by = defaultdict(lambda: [0, 0])
        toks = []
        for q in qs:
            r = rows.get(q["question_id"])
            if not r:
                continue
            ok = evidence_all(q, r["user"])
            if ok is None:
                continue
            by[q["question_type"]][0] += ok
            by[q["question_type"]][1] += 1
            toks.append(len(r["user"] or "") // 4)
        total = sum(v[0] for v in by.values()), sum(v[1] for v in by.values())
        print(f"{arm:8} all evidence {total[0]}/{total[1]}  tokens median {statistics.median(toks):.0f}  "
              + "  ".join(f"{k[:14]} {v[0]}/{v[1]}" for k, v in sorted(by.items())), flush=True)


if __name__ == "__main__":
    main()
