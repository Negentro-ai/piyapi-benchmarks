"""LoCoMo: evidence in context against retrieval depth (no model calls).

For each arm, every question's context-only /ask (the same request as locomo_run.py's contexts stage, plus the arm's
options) is fetched from the vendor-api server and saved to work/locomo/depth_<arm>.jsonl. Then, per arm: how many
questions have every evidence turn in the context, some, or none, and the context size.

  PIY_BASE=http://localhost:8024 ARMS=default,large,k20,k30 python3 benchmarks/vendor_parity/locomo_depth_sweep.py
  SAMPLE=400 (seeded subset)   REPORT_ONLY=1 (stats from saved files)
Arms: default (no options), large (readerClass "large"), kN (topK N), largekN (both).
"""
import json
import os
import random
import re
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, call, read_jsonl, write_jsonl  # noqa: E402

HERE = Path(__file__).resolve().parent
WORK = HERE / "work" / "locomo"
BASE_CTX = WORK / "contexts.jsonl"  # questions, evidence ids, reference dates (from locomo_run.py contexts)
NS = "lcm_conv"
norm = lambda x: re.sub(r"\s+", " ", x.lower()).strip()


def arm_options(arm: str) -> dict:
    o = {}
    m = re.fullmatch(r"(large)?(?:k(\d+))?", arm)
    if arm == "default" or not m:
        return o
    if m.group(1):
        o["readerClass"] = "large"
    if m.group(2):
        o["topK"] = int(m.group(2))
    return o


def turns():
    data = json.load(open(ROOT / "benchmarks/data/locomo10.json"))
    t = {}
    for ci, s in enumerate(data):
        for k, v in s["conversation"].items():
            if isinstance(v, list):
                for x in v:
                    t[(ci, x["dia_id"])] = x.get("text", "")
    return t


# The packer notes resolved dates after relative phrases ("last year [≈2022]", "yesterday [2023-10-19]"); they are
# removed before matching, or an evidence turn with such a phrase in its first 80 characters is never found.
DATE_NOTE = re.compile(r" \[(?:≈|\d{4})[^\]\n]*\]")


def evidence_state(r, turn):
    c = norm(DATE_NOTE.sub("", r.get("user") or ""))
    evs = [norm(turn.get((r["conv"], e), ""))[:80] for e in r.get("evidence", [])]
    evs = [e for e in evs if len(e) > 10]
    if not evs:
        return "unlisted"
    k = sum(e in c for e in evs)
    return "all" if k == len(evs) else ("some" if k else "none")


def fetch(arm: str, qs: list) -> Path:
    path = WORK / f"depth_{arm}.jsonl"
    done = {r["qid"]: r for r in read_jsonl(path)} if path.exists() else {}
    todo = [q for q in qs if q["qid"] not in done]
    opts = arm_options(arm)

    def one(q):
        query = f"Today is {q['reference_date'][:10]}. " + q["question"] if q.get("reference_date") else q["question"]
        for _ in range(3):
            code, b, dt = call("post", "/api/v1/ask", timeout=240,
                               json={"query": query, "namespace": f"{NS}{q['conv']}", "returnContextOnly": True,
                                     "contextMode": "lean", "noCache": True, "skipPhiSanitization": True, **opts})
            if code == 200:
                keep = {k: q[k] for k in ("qid", "conv", "category", "question", "answer", "evidence", "reference_date")}
                return {**keep, "system": b.get("systemPrompt"), "user": b.get("userMessage"), "ms": round(dt * 1000)}
            time.sleep(2)
        return None

    rows = list(done.values())
    with ThreadPoolExecutor(int(os.environ.get("QPAR", 4))) as ex:
        for i, r in enumerate(ex.map(one, todo)):
            if r:
                rows.append(r)
            if (i + 1) % 200 == 0:
                write_jsonl(path, rows)
                print(f"  {arm}: {i + 1}/{len(todo)}", flush=True)
    write_jsonl(path, rows)
    return path


def main():
    base = [{k: r[k] for k in ("qid", "conv", "category", "question", "answer", "evidence", "reference_date")}
            for r in read_jsonl(BASE_CTX)]
    if os.environ.get("SAMPLE"):
        base = random.Random(7).sample(base, int(os.environ["SAMPLE"]))
    ids = {q["qid"] for q in base}
    turn = turns()
    for arm in os.environ.get("ARMS", "default,large").split(","):
        path = WORK / f"depth_{arm}.jsonl"
        if not os.environ.get("REPORT_ONLY"):
            t0 = time.time()
            fetch(arm, base)
            print(f"{arm}: fetched in {time.time() - t0:.0f}s", flush=True)
        rows = [r for r in read_jsonl(path) if r["qid"] in ids]
        st = [evidence_state(r, turn) for r in rows]
        toks = [len(r.get("user") or "") // 4 for r in rows]
        ms = [r["ms"] for r in rows]
        print(f"{arm:10} n {len(rows)}  all {st.count('all')}  some {st.count('some')}  none {st.count('none')}  "
              f"tokens median {statistics.median(toks):.0f} p90 {sorted(toks)[int(0.9 * len(toks))]}  "
              f"latency median {statistics.median(ms):.0f} ms", flush=True)


if __name__ == "__main__":
    main()
