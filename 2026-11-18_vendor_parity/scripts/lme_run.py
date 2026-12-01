"""LongMemEval-S (all 500) on PiyAPI under mem0's published protocol (github.com/mem0ai/memory-benchmarks commit 4b61c5d,
upstream_mem0/benchmarks/longmemeval): mem0's answer prompt (its <mem_thinking> reasoning removed before judging) and
mem0's single lenient yes/no judge prompt for every question type.

PiyAPI's contexts are the final configuration's saved /ask contexts (benchmarks/longmemeval/live_cost_eval/out/ctx/
final1112_L_<question_id>.json, built 12 Nov: the ones behind the published 92.4% under the official gpt-4o judge).
Arms: mem0prompt = those memories in mem0's answer prompt; product = PiyAPI's own prompt (system + user message).
Reader and judge: Claude Haiku 5.5 through claude_guard (mem0's platform run does not record its models; its LoCoMo and
BEAM runs used gpt-5).

  python3 benchmarks/vendor_parity/lme_run.py answer <arm> [--plan] | judge <arm> [--plan] | rejudge <arm> [--plan] | report
rejudge: one more judge call for each verdict whose label contradicts the judge's own summary (both kept).
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import JUDGE, READER, ROOT, body, judge_body, repair_truncated, guard, read_jsonl, run_batch, write_jsonl  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE / "results" / "longmemeval"
CTX = ROOT / "benchmarks/longmemeval/live_cost_eval/out/ctx"
DATA = ROOT / "benchmarks/longmemeval/data/longmemeval_s_cleaned.json"
CAP = float(os.environ.get("VP_CAP", "3"))
_spec = importlib.util.spec_from_file_location("mem0_lme_prompts", HERE / "upstream_mem0/benchmarks/longmemeval/prompts.py")
M = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M)  # type: ignore[union-attr]


def human_date(s: str) -> str:
    """mem0's parse_longmemeval_date_human: '2023/05/01 (Mon) 21:05' -> 'Monday, May 01, 2023'."""
    try:
        return datetime.strptime(re.sub(r"\s*\([A-Za-z]+\)\s*", " ", s).strip(), "%Y/%m/%d %H:%M").strftime("%A, %B %d, %Y")
    except (ValueError, TypeError):
        return s


def load():
    rows = []
    for q in json.load(open(DATA)):
        c = CTX / f"final1112_L_{q['question_id']}.json"
        if not c.exists():
            continue
        ctx = json.load(open(c))
        rows.append({"qid": q["question_id"], "type": q["question_type"], "question": q["question"],
                     "answer": str(q["answer"]), "qdate": human_date(q.get("question_date", "")),
                     "system": ctx["systemPrompt"], "user": ctx["userMessage"]})
    return rows


def answer_body(arm, r):
    if arm.startswith("product"):
        return body(READER, r["user"], system=r["system"] or "", max_tokens=2000)
    i = r["user"].rfind("\nCurrent date:")
    block = (r["user"][:i] if i >= 0 else r["user"]).strip()
    p = M.get_answer_generation_prompt(r["question"], [{"memory": "<<PIYAPI_MEMORIES>>"}], r["qdate"])
    assert "- <<PIYAPI_MEMORIES>>" in p
    return body(READER, p.replace("- <<PIYAPI_MEMORIES>>", block), max_tokens=4000)


def final(text):
    t = re.sub(r"[<\[]mem_thinking[>\]].*?[<\[]/mem_thinking[>\]]", "", text or "", flags=re.DOTALL).strip()
    return t.rsplit("ANSWER:", 1)[-1].strip() if "ANSWER:" in t else t


def yes_no(raw):
    """mem0's _parse_yes_no_judgment."""
    text = (raw or "").strip()
    if not text:
        return None
    region = re.split(r"</judge_thinking>|</thinking>", text, flags=re.IGNORECASE)[-1].strip()
    for line in reversed([l.strip().lower() for l in region.splitlines() if l.strip()]):
        if line in ("yes", "no"):
            return line == "yes"
    m = re.findall(r"\b(yes|no)\b", region.lower())
    return (m[-1] == "yes") if m else text.lower().startswith("yes")


def sample(rows):
    """LME_SAMPLE=N: a seeded sample of N questions in the same question-type proportions (all rows when unset)."""
    n = int(os.environ.get("LME_SAMPLE", "0"))
    if not n or n >= len(rows):
        return rows
    import random
    keep = set()
    for t in sorted({r["type"] for r in rows}):
        ids = sorted(r["qid"] for r in rows if r["type"] == t)
        keep |= set(random.Random(f"lme-sample-{t}-7").sample(ids, min(round(n * len(ids) / len(rows)), len(ids))))
    return [r for r in rows if r["qid"] in keep]


def cmd_answer(arm, plan):
    rows = sample(load())
    path = RES / f"answers_{arm}.jsonl"
    done = {x["qid"] for x in read_jsonl(path) if x.get("answer_text")}
    todo = [r for r in rows if r["qid"] not in done]
    bodies = [answer_body(arm, r) for r in todo]
    g = guard("vendor_lme", CAP)
    if plan:
        print(json.dumps(g.plan(bodies, batch=True, expected_output=700 if arm == "mem0prompt" else 300), indent=1))
        return
    texts = run_batch(g, bodies, f"lme_answer_{arm}_{len(bodies)}")
    out = read_jsonl(path) + [{"qid": r["qid"], "type": r["type"], "question": r["question"], "gold": r["answer"],
                               "qdate": r["qdate"], "raw": t, "answer_text": final(t) or None, "reader": READER}
                              for r, t in zip(todo, texts)]
    write_jsonl(path, out)
    print(f"LME {arm}: {sum(1 for t in texts if t)} answered of {len(todo)}; spent ${g.spent():.4f} of ${CAP}")
    fixed = {rows[i]["qid"]: t for i, t in repair_truncated(g, rows, lambda r: answer_body(arm, r), f"lme_answer_{arm}").items()}
    if fixed:
        out = read_jsonl(path)
        for x in out:
            if x["qid"] in fixed:
                x["raw"], x["answer_text"], x["repaired"] = fixed[x["qid"]], final(fixed[x["qid"]]), True
        write_jsonl(path, out)


def cmd_judge(arm, plan):
    ans = [a for a in read_jsonl(RES / f"answers_{arm}.jsonl") if a.get("answer_text")]
    path = RES / f"judged_{arm}.jsonl"
    done = {x["qid"] for x in read_jsonl(path) if x.get("correct") is not None}
    todo = [a for a in ans if a["qid"] not in done]
    bodies = [judge_body(JUDGE, M.get_judge_prompt(a["type"], a["qid"], a["question"], a["gold"], a["answer_text"], a["qdate"])) for a in todo]
    g = guard("vendor_lme", CAP)
    if plan:
        print(json.dumps(g.plan(bodies, batch=True, expected_output=400), indent=1))
        return
    texts = run_batch(g, bodies, f"lme_judge_{arm}_{len(bodies)}")
    rows = [x for x in read_jsonl(path) if x.get("correct") is not None] + [
        {"qid": a["qid"], "type": a["type"], "correct": yes_no(t), "judge_raw": t, "judge": JUDGE} for a, t in zip(todo, texts)]
    write_jsonl(path, rows)
    print(f"LME {arm}: judged {sum(1 for t in texts if t)} of {len(todo)}; spent ${g.spent():.4f} of ${CAP}")


def cmd_rejudge(arm, plan):
    """Ask the judge again, once, for verdicts whose label contradicts the judge's own closing summary (either
    direction; judge_consistency.contradicts). Same prompt, more thinking (effort medium, 3,000 tokens), so the request
    differs from the cached first one. The new verdict replaces the old one; the first is kept in first_correct /
    first_judge_raw, and the row is marked rejudged. A re-ask that contradicts itself again keeps the first verdict."""
    from judge_consistency import contradicts
    ans = {a["qid"]: a for a in read_jsonl(RES / f"answers_{arm}.jsonl") if a.get("answer_text")}
    path = RES / f"judged_{arm}.jsonl"
    rows = read_jsonl(path)
    todo = [r for r in rows if not r.get("rejudged") and r["qid"] in ans and contradicts(r.get("judge_raw", ""), r.get("correct"))]
    print(f"LME {arm}: {len(todo)} verdicts contradict their own summary", flush=True)
    if not todo:
        return
    bodies = [body(JUDGE, M.get_judge_prompt(a["type"], a["qid"], a["question"], a["gold"], a["answer_text"], a["qdate"]),
                   max_tokens=3000, effort="medium") for a in (ans[r["qid"]] for r in todo)]
    g = guard("vendor_lme", CAP)
    if plan:
        print(json.dumps(g.plan(bodies, batch=True, expected_output=800), indent=1))
        return
    texts = run_batch(g, bodies, f"lme_rejudge_{arm}_{len(bodies)}")
    by = {r["qid"]: t for r, t in zip(todo, texts)}
    changed = 0
    for r in rows:
        t = by.get(r["qid"])
        if t is None:
            continue
        new = yes_no(t)
        if new is None or contradicts(t, new):
            continue
        r.update(first_correct=r["correct"], first_judge_raw=r["judge_raw"], correct=new, judge_raw=t,
                 rejudged="label contradicted the judge's own summary")
        changed += new != r["first_correct"]
    write_jsonl(path, rows)
    print(f"LME {arm}: re-judged {sum(1 for t in texts if t)}, verdicts changed {changed}; spent ${g.spent():.4f} of ${CAP}")


def cmd_report():
    out = {"questions": len(load()), "reader": READER, "judge": JUDGE, "arms": {}}
    for arm in ("mem0prompt", "product", "mem0prompt_sonnet", "product_sonnet"):
        j = [x for x in read_jsonl(RES / f"judged_{arm}.jsonl") if x.get("correct") is not None]
        if not j:
            continue
        types = sorted({x["type"] for x in j})
        out["arms"][arm] = {"correct": sum(x["correct"] for x in j), "judged": len(j),
                            "by_type": {t: {"correct": sum(x["correct"] for x in j if x["type"] == t),
                                            "n": sum(1 for x in j if x["type"] == t)} for t in types}}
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
        cmd_judge(a[1], "--plan" in a)
    elif a[0] == "rejudge":
        cmd_rejudge(a[1], "--plan" in a)
    elif a[0] == "report":
        cmd_report()
    else:
        sys.exit(__doc__)
