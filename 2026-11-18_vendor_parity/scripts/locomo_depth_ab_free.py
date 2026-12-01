"""Paired graded A/B of LoCoMo retrieval depth on the free OpenAI pool (no paid calls).

Same questions, two contexts (locomo_depth_sweep.py's saved files), mem0's protocol for both: their answer prompt
(text after "ANSWER:") and their lenient judge with its system prompt. Reader and judge are a free-pool model
(default gpt-5-mini), so the result says whether a deeper context helps or hurts a reader, not what Claude would
score; the published numbers stay Claude's.

Questions (seeded, from all 1,540): CHANGED = a sample of those whose evidence state differs between the two arms
(measures the gain), SAME = a sample of those with every evidence turn in both (measures the cost of a longer
context). The full-set estimate weights each stratum by its size.

  A=default B=k50 N_CHANGED=80 N_SAME=80 DAILY_TOKENS=3000000 python3 benchmarks/vendor_parity/locomo_depth_ab_free.py
  REPORT_ONLY=1 (results only)

Keys and the daily cap: free_pool.py (DAILY_TOKENS caps ALL of this harness's free-pool runs together per UTC day;
usage in results/locomo_depth_ab/<A>_vs_<B>.cost.json, mirrored where the other free-pool jobs look).
Resumable: every answer and verdict is appended as it arrives.
"""
import json
import os
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import parse_label, read_jsonl  # noqa: E402
from free_pool import FreePool, today  # noqa: E402
from locomo_depth_sweep import evidence_state, turns  # noqa: E402
from locomo_run import M, final_answer, memory_block  # noqa: E402

HERE = Path(__file__).resolve().parent
A, B = os.environ.get("A", "default"), os.environ.get("B", "k50")
MODEL = os.environ.get("FREE_MODEL", "gpt-5-mini")
EFFORT = os.environ.get("REASONING_EFFORT", "low")
DAILY = int(os.environ.get("DAILY_TOKENS", "3000000"))
OUT = HERE / "results" / "locomo_depth_ab"
OUT.mkdir(parents=True, exist_ok=True)
ROWS = OUT / f"{A}_vs_{B}.jsonl"
COST = OUT / f"{A}_vs_{B}.cost.json"
lock = threading.Lock()


POOL = FreePool(COST, "locomo_depth_ab", DAILY, model=MODEL, effort=EFFORT)
cost = POOL.cost
chat = POOL.chat


def answer_and_judge(r: dict) -> dict:
    prompt = M.ANSWER_GENERATION_PROMPT.format(memories=memory_block(r["user"]), question=r["question"],
                                               reference_date=r["reference_date"])
    raw = chat(prompt)
    ans = final_answer("mem0prompt", raw)
    jt = chat(M.get_judge_prompt(r["category"], r["question"], M.preprocess_answer(r["category"], r["answer"]), ans),
              system=M.JUDGE_SYSTEM_PROMPT, max_out=2000)
    return {"answer": ans, "correct": parse_label(jt), "judge_raw": jt[-400:]}


def main():
    turn = turns()
    ctx = {arm: {r["qid"]: r for r in read_jsonl(HERE / "work/locomo" / f"depth_{arm}.jsonl")} for arm in (A, B)}
    common = sorted(set(ctx[A]) & set(ctx[B]))
    st = {q: (evidence_state(ctx[A][q], turn), evidence_state(ctx[B][q], turn)) for q in common}
    changed = [q for q in common if st[q][0] != st[q][1]]
    same = [q for q in common if st[q] == ("all", "all")]
    rng = random.Random(11)
    pick = rng.sample(changed, min(len(changed), int(os.environ.get("N_CHANGED", 80))))
    pick += rng.sample(same, min(len(same), int(os.environ.get("N_SAME", 80))))
    done = {(x["qid"], x["arm"]): x for x in read_jsonl(ROWS)} if ROWS.exists() else {}
    if not os.environ.get("REPORT_ONLY"):
        todo = [(q, arm) for q in pick for arm in (A, B) if (q, arm) not in done]
        print(f"{len(pick)} questions ({len(changed)} changed, {len(same)} all-evidence in both), {len(todo)} reads to do; "
              f"used today {cost['by_day'].get(today(), 0):,} of {DAILY:,}", flush=True)

        def one(item):
            q, arm = item
            r = ctx[arm][q]
            res = answer_and_judge(r)
            row = {"qid": q, "arm": arm, "stratum": "changed" if q in changed else "same", "category": r["category"],
                   "evidence": st[q][0 if arm == A else 1], "tokens": len(r["user"] or "") // 4, **res}
            with lock:
                with open(ROWS, "a") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            return row

        with ThreadPoolExecutor(int(os.environ.get("QPAR", 4))) as ex:
            for i, _ in enumerate(ex.map(one, todo)):
                if (i + 1) % 40 == 0:
                    print(f"  {i + 1}/{len(todo)}  used today {cost['by_day'].get(today(), 0):,}", flush=True)
        done = {(x["qid"], x["arm"]): x for x in read_jsonl(ROWS)}
    # Paired results per stratum and the weighted full-set estimate.
    est = 0.0
    for name, pool in (("changed", changed), ("same", same)):
        qs = [q for q in pick if q in pool and (q, A) in done and (q, B) in done
              and done[(q, A)]["correct"] is not None and done[(q, B)]["correct"] is not None]
        if not qs:
            continue
        a = sum(done[(q, A)]["correct"] for q in qs)
        b = sum(done[(q, B)]["correct"] for q in qs)
        wins = sum(done[(q, B)]["correct"] and not done[(q, A)]["correct"] for q in qs)
        losses = sum(done[(q, A)]["correct"] and not done[(q, B)]["correct"] for q in qs)
        est += (b - a) / len(qs) * len(pool)
        print(f"{name:8} n {len(qs):3}  {A} {a}  {B} {b}  {B} wins {wins} / losses {losses}  (stratum size {len(pool)})")
    print(f"estimated net change on all 1,540 from these strata: {est:+.0f} questions ({MODEL}, {EFFORT} effort)")
    print(f"tokens used: {cost['in'] + cost['out']:,} in {cost['calls']} calls; today {cost['by_day'].get(today(), 0):,}")


if __name__ == "__main__":
    main()
