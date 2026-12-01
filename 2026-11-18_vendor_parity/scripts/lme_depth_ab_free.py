"""Paired graded A/B of LongMemEval retrieval depth on the free OpenAI pool (no paid calls).

Same questions, two contexts from lme_depth_sweep.py (work/lme_depth/<arm>.jsonl: the system prompt and user message
/ask returned), read as PiyAPI's own prompt by a free-pool model (default gpt-5-mini), judged with mem0's LongMemEval
judge and its parser. The result says whether a deeper context helps a reader on these question types, not what
Claude would score.

Questions (seeded): CHANGED = every question of TYPES whose evidence state differs between the arms; SAME = a sample
of those with every evidence turn in both arms (the cost of a longer context). The full-type estimate weights each
stratum by its size.

  A=default B=k50 TYPES=multi-session,temporal-reasoning N_SAME=40 DAILY_TOKENS=4200000 \
    python3 benchmarks/vendor_parity/lme_depth_ab_free.py          (REPORT_ONLY=1 for results only)
DAILY_TOKENS caps ALL of this harness's free-pool runs together for the UTC day (free_pool.py).
"""
import json
import os
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import read_jsonl  # noqa: E402
from free_pool import FreePool, today  # noqa: E402
from lme_depth_sweep import evidence_all, questions  # noqa: E402
from lme_run import M, human_date, yes_no  # noqa: E402

HERE = Path(__file__).resolve().parent
A, B = os.environ.get("A", "default"), os.environ.get("B", "k50")
OUT = HERE / "results" / "lme_depth_ab"
OUT.mkdir(parents=True, exist_ok=True)
ROWS = OUT / f"{A}_vs_{B}.jsonl"
POOL = FreePool(OUT / f"{A}_vs_{B}.cost.json", "lme_depth_ab", int(os.environ.get("DAILY_TOKENS", "4200000")),
                model=os.environ.get("FREE_MODEL", "gpt-5-mini"), effort=os.environ.get("REASONING_EFFORT", "low"))
lock = threading.Lock()


def main():
    qs = {q["question_id"]: q for q in questions()}
    ctx = {arm: {r["qid"]: r for r in read_jsonl(HERE / "work/lme_depth" / f"{arm}.jsonl")} for arm in (A, B)}
    ids = sorted(set(qs) & set(ctx[A]) & set(ctx[B]))
    st = {q: (evidence_all(qs[q], ctx[A][q]["user"]), evidence_all(qs[q], ctx[B][q]["user"])) for q in ids}
    changed = [q for q in ids if st[q][0] is not None and st[q][0] != st[q][1]]
    same = [q for q in ids if st[q] == (True, True)]
    pick = changed + random.Random(13).sample(same, min(len(same), int(os.environ.get("N_SAME", 40))))
    done = {(x["qid"], x["arm"]): x for x in read_jsonl(ROWS)} if ROWS.exists() else {}
    if not os.environ.get("REPORT_ONLY"):
        todo = [(q, arm) for q in pick for arm in (A, B) if (q, arm) not in done]
        print(f"{len(pick)} questions ({len(changed)} changed, {len(same)} all-evidence in both), {len(todo)} reads; "
              f"free-pool tokens used today by this harness {POOL.today_total():,} of {POOL.daily:,}", flush=True)

        def one(item):
            q, arm = item
            r, item_q = ctx[arm][q], qs[q]
            ans = POOL.chat(r["user"] or "", system=r["system"] or None)
            jt = POOL.chat(M.get_judge_prompt(item_q["question_type"], q, item_q["question"], str(item_q["answer"]), ans,
                                              human_date(item_q.get("question_date", ""))), max_out=3000)
            row = {"qid": q, "arm": arm, "type": item_q["question_type"], "stratum": "changed" if q in changed else "same",
                   "evidence": st[q][0 if arm == A else 1], "tokens": len(r["user"] or "") // 4, "answer": ans,
                   "correct": yes_no(jt), "judge_raw": jt[-400:]}
            with lock:
                with open(ROWS, "a") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            return row

        with ThreadPoolExecutor(int(os.environ.get("QPAR", 4))) as ex:
            for i, _ in enumerate(ex.map(one, todo)):
                if (i + 1) % 20 == 0:
                    print(f"  {i + 1}/{len(todo)}  used today {POOL.today_total():,}", flush=True)
        done = {(x["qid"], x["arm"]): x for x in read_jsonl(ROWS)}
    est = 0.0
    for name, pool in (("changed", changed), ("same", same)):
        qq = [q for q in pick if q in pool and (q, A) in done and (q, B) in done
              and done[(q, A)]["correct"] is not None and done[(q, B)]["correct"] is not None]
        if not qq:
            continue
        a = sum(done[(q, A)]["correct"] for q in qq)
        b = sum(done[(q, B)]["correct"] for q in qq)
        wins = sum(done[(q, B)]["correct"] and not done[(q, A)]["correct"] for q in qq)
        losses = sum(done[(q, A)]["correct"] and not done[(q, B)]["correct"] for q in qq)
        est += (b - a) / len(qq) * len(pool)
        print(f"{name:8} n {len(qq):3}  {A} {a}  {B} {b}  {B} wins {wins} / losses {losses}  (stratum size {len(pool)})")
    print(f"estimated net change on these types from the strata: {est:+.1f} questions ({POOL.model}, {POOL.effort})")
    print(f"this run's tokens: {POOL.cost['in'] + POOL.cost['out']:,}; harness total today {POOL.today_total():,} ({today()})")


if __name__ == "__main__":
    main()
