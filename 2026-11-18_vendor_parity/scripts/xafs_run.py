"""xAFS (Supermemory's file-system benchmark; 94 questions of dp_001-011 as loaded here, dp_012-013 skipped for disk)
graded with Claude Haiku 5.5 through claude_guard instead of the free Gemini pair benchmarks/xafs/answer.py uses, so the
current code's number lands today. Same reader inputs and the same judge prompt as answer.py:
  round19  PiyAPI's saved /ask prompts of round 19 (benchmarks/xafs/work/ctx_r19c.jsonl, rounds 3-19 on)
  round2   the 'on' arm's prompts graded on Gemini (benchmarks/xafs/work/ctx_on.jsonl), for the reader-only delta
  oracle   only the question's gold files, with the round-19 system prompt (the ceiling)

  python3 benchmarks/vendor_parity/xafs_run.py answer <arm> [--plan] | judge <arm> | report
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import JUDGE, READER, ROOT, body, judge_body, repair_truncated, guard, read_jsonl, run_batch, write_jsonl  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE / "results" / "xafs"
XD = ROOT / "benchmarks/xafs/data"
W = ROOT / "benchmarks/xafs/work"
CAP = float(os.environ.get("VP_CAP", "2"))
ARMS = {"round19": W / "ctx_r19c.jsonl", "round2": W / "ctx_on.jsonl"}
# benchmarks/xafs/answer.py JUDGE_PROMPT, verbatim.
JUDGE_PROMPT = """You grade an answer against a gold answer. The candidate is CORRECT if it states the same facts as the gold answer for every part the question asks (paraphrase and format differences are fine; extra correct detail is fine). It is INCORRECT if any asked part is missing, wrong, or contradicts the gold, or if it says it does not know.
Question: {q}
Gold answer: {g}
Candidate answer: {a}
Reply with one word: CORRECT or INCORRECT."""


def questions():
    out = {}
    for dp in sorted(d for d in os.listdir(XD) if d.startswith("dp_") and (XD / d / "question.json").exists()):
        for q in json.load(open(XD / dp / "question.json")):
            out[(dp, q["id"])] = q
    return out


def prompts(arm):
    arm = arm.split("_")[0]  # "round19_sonnet" reads round19's prompts
    base = {(c["dp"], c["id"]): c for c in read_jsonl(ARMS["round19"])}
    if arm in ARMS:
        return {(c["dp"], c["id"]): (c["system"], c["user"]) for c in read_jsonl(ARMS[arm])}
    qs = questions()
    out = {}
    for k, c in base.items():
        q = qs[k]
        files = "".join(f'<memory source="{g}">\n{open(XD / k[0] / g, encoding="utf-8", errors="replace").read()}\n</memory>\n\n'
                        for g in q["gold_file_ids"])
        out[k] = (c["system"], f"Memories:\n\n{files}Question: {q['prompt']}")
    return out


def cmd_answer(arm, plan):
    ps = prompts(arm)
    path = RES / f"answers_{arm}.jsonl"
    done = {(x["dp"], x["id"]) for x in read_jsonl(path) if x.get("answer")}
    keys = [k for k in sorted(ps) if k not in done]
    bodies = [body(READER, ps[k][1], system=ps[k][0] or "", max_tokens=4000) for k in keys]
    g = guard("vendor_xafs", CAP)
    if plan:
        print(json.dumps(g.plan(bodies, batch=True, expected_output=500), indent=1))
        return
    texts = run_batch(g, bodies, f"xafs_answer_{arm}_{len(bodies)}")
    write_jsonl(path, read_jsonl(path) + [{"dp": k[0], "id": k[1], "answer": (t or "").strip() or None, "reader": READER}
                                          for k, t in zip(keys, texts)])
    print(f"xAFS {arm}: {sum(1 for t in texts if t)} answered of {len(keys)}; spent ${g.spent():.4f} of ${CAP}")
    allk = sorted(ps)
    fixed = {allk[i]: t for i, t in repair_truncated(
        g, allk, lambda k: body(READER, ps[k][1], system=ps[k][0] or "", max_tokens=4000), f"xafs_answer_{arm}").items()}
    if fixed:
        rows = read_jsonl(path)
        for x in rows:
            if (x["dp"], x["id"]) in fixed:
                x["answer"], x["repaired"] = fixed[(x["dp"], x["id"])].strip(), True
        write_jsonl(path, rows)


def cmd_judge(arm):
    qs = questions()
    ans = [a for a in read_jsonl(RES / f"answers_{arm}.jsonl") if a.get("answer")]
    path = RES / f"judged_{arm}.jsonl"
    done = {(x["dp"], x["id"]) for x in read_jsonl(path) if x.get("correct") is not None}
    todo = [a for a in ans if (a["dp"], a["id"]) not in done]
    bodies = [judge_body(JUDGE, JUDGE_PROMPT.format(q=qs[(a["dp"], a["id"])]["prompt"], g=qs[(a["dp"], a["id"])]["gold_answer"],
                                              a=a["answer"])) for a in todo]
    g = guard("vendor_xafs", CAP)
    texts = run_batch(g, bodies, f"xafs_judge_{arm}_{len(bodies)}")
    rows = [x for x in read_jsonl(path) if x.get("correct") is not None] + [
        {"dp": a["dp"], "id": a["id"], "family": qs[(a["dp"], a["id"])]["family"],
         "correct": (None if not t else ("INCORRECT" not in t.upper() and "CORRECT" in t.upper())), "judge_raw": t}
        for a, t in zip(todo, texts)]
    write_jsonl(path, rows)
    print(f"xAFS {arm}: judged {len(todo)}; spent ${g.spent():.4f} of ${CAP}")


def cmd_report():
    out = {"reader": READER, "judge": JUDGE, "arms": {}}
    for arm in ("round19", "round2", "oracle", "round19_sonnet", "oracle_sonnet"):
        j = [x for x in read_jsonl(RES / f"judged_{arm}.jsonl") if x.get("correct") is not None]
        if j:
            fams = sorted({x["family"] for x in j})
            out["arms"][arm] = {"correct": sum(x["correct"] for x in j), "judged": len(j),
                                "by_family": {f: {"correct": sum(x["correct"] for x in j if x["family"] == f),
                                                  "n": sum(1 for x in j if x["family"] == f)} for f in fams}}
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a:
        sys.exit(__doc__)
    if a[0] == "answer":
        cmd_answer(a[1], "--plan" in a)
    elif a[0] == "judge":
        cmd_judge(a[1])
    elif a[0] == "report":
        cmd_report()
