"""BEAM (1M: 35 conversations / 700 questions; 10M: 10 / 200) on PiyAPI under mem0's published protocol
(github.com/mem0ai/memory-benchmarks commit 4b61c5d, upstream_mem0/benchmarks/beam): every rubric item judged on its
own (0 / 0.5 / 1), a question's score is the mean, it passes at >= 0.5; headline = pass rate and mean score. (mem0
also logs a Kendall tau for event ordering, outside the headline; not computed here.)

PiyAPI's retrieval comes from the product's own context builder run by benchmarks/harness/beam_lean_recall.ts
--dump-prompts (no model, no database; see that file for what is real and what is approximated). Arms:
  mem0prompt  the memories PiyAPI shows, in mem0's BEAM answer prompt (numbered, dated, oldest first)
  product     PiyAPI's own /ask prompt (system + user message) as built for the question
Reader and judge: Claude Haiku 5.5 through claude_guard (mem0 used gpt-5 for both).

  python3 benchmarks/vendor_parity/beam_run.py <10M|1M> answer <arm> [--plan] | judge <arm> [--plan] | report
Input: benchmarks/vendor_parity/work/beam/<split>_prompts.jsonl (the rig's dump).
"""
from __future__ import annotations

import importlib.util
import json
import os
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import JUDGE, READER, ROOT, body, judge_body, repair_truncated, guard, read_jsonl, run_batch, write_jsonl  # noqa: E402

HERE = Path(__file__).resolve().parent
CAP = float(os.environ.get("VP_CAP", "4"))
_spec = importlib.util.spec_from_file_location("mem0_beam_prompts", HERE / "upstream_mem0/benchmarks/beam/prompts.py")
M = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M)  # type: ignore[union-attr]


def rubric(split: str, conv: str, category: str, idx: int):
    pq = json.load(open(ROOT / f"benchmarks/data/beam/{split}/{conv}/probing_questions.json"))
    q = pq[category][idx]
    r = q.get("rubric", [])
    if isinstance(r, dict):
        r = [n.get("description", str(n)) if isinstance(n, dict) else str(n) for n in r.get("nuggets", [])]
    return [str(x) for x in (r if isinstance(r, list) else [r]) if str(x).strip()]


def load(split: str):
    rows = read_jsonl(HERE / f"work/beam/{split}_prompts.jsonl")
    for r in rows:
        idx = int(r["questionId"].rsplit("_", 1)[1])
        r["rubric"] = rubric(split, r["conversationId"], r["category"], idx)
    return rows


def answer_body(arm, r):
    if arm == "product":
        return body(READER, r["prompt"]["user"], system=r["prompt"]["system"] or "", max_tokens=2500)
    # mem0's template with PiyAPI's packed memories (what the product's reader gets) in place of its numbered list.
    user = r["prompt"]["user"]
    i = user.rfind("\nCurrent date:")
    block = (user[:i] if i >= 0 else user).strip()
    prompt = M.get_beam_answer_generation_prompt(r["question"], [{"memory": "<<PIYAPI_MEMORIES>>"}])
    assert "1. <<PIYAPI_MEMORIES>>" in prompt
    return body(READER, prompt.replace("1. <<PIYAPI_MEMORIES>>", block), max_tokens=2500)


def cmd_answer(split, arm, plan):
    rows = load(split)
    path = HERE / f"results/beam/{split}_answers_{arm}.jsonl"
    done = {x["questionId"] for x in read_jsonl(path) if x.get("answer_text")}
    todo = [r for r in rows if r["questionId"] not in done]
    bodies = [answer_body(arm, r) for r in todo]
    g = guard(f"vendor_beam_{split}", CAP)
    if plan:
        print(json.dumps(g.plan(bodies, batch=True, expected_output=500), indent=1))
        return
    texts = run_batch(g, bodies, f"beam_{split}_answer_{arm}_{len(bodies)}")
    out = read_jsonl(path) + [{"questionId": r["questionId"], "category": r["category"], "question": r["question"],
                               "rubric": r["rubric"], "raw": t,
                               "answer_text": (t.rsplit("ANSWER:", 1)[-1].strip() if t and "ANSWER:" in t else (t or "").strip()) or None,
                               "reader": READER} for r, t in zip(todo, texts)]
    write_jsonl(path, out)  # saved before judging
    print(f"BEAM-{split} {arm}: {sum(1 for t in texts if t)} answered of {len(todo)}; spent ${g.spent():.4f} of ${CAP}")
    fixed = {rows[i]["questionId"]: t for i, t in
             repair_truncated(g, rows, lambda r: answer_body(arm, r), f"beam_{split}_answer_{arm}").items()}
    if fixed:
        out = read_jsonl(path)
        for x in out:
            if x["questionId"] in fixed:
                t = fixed[x["questionId"]]
                x["raw"], x["answer_text"], x["repaired"] = t, (t.rsplit("ANSWER:", 1)[-1].strip() if "ANSWER:" in t else t.strip()), True
        write_jsonl(path, out)


def nugget_score(text):
    """mem0's judge_single_nugget parse and clamp (0 / 0.5 / 1)."""
    if not text:
        return None
    s, e = text.find("{"), text.rfind("}")
    raw = None
    if s >= 0 and e > s:
        try:
            raw = json.loads(text[s:e + 1])
        except ValueError:
            raw = None
    if isinstance(raw, dict):
        try:
            v = float(raw.get("score", 0.0))
        except (TypeError, ValueError):
            v = 0.0
        return 1.0 if v >= 0.75 else 0.5 if v >= 0.25 else 0.0
    return 1.0 if "1.0" in text else 0.5 if "0.5" in text else 0.0


def cmd_judge(split, arm, plan):
    ans = [a for a in read_jsonl(HERE / f"results/beam/{split}_answers_{arm}.jsonl") if a.get("answer_text")]
    path = HERE / f"results/beam/{split}_judged_{arm}.jsonl"
    done = {x["questionId"] for x in read_jsonl(path)}
    todo = [a for a in ans if a["questionId"] not in done and a["rubric"]]
    pairs = [(a, n) for a in todo for n in a["rubric"]]
    bodies = [judge_body(JUDGE, M.get_beam_nugget_judge_prompt(a["question"], n, a["answer_text"]),
                   system=M.BEAM_JUDGE_SYSTEM_PROMPT) for a, n in pairs]
    g = guard(f"vendor_beam_{split}", CAP)
    if plan:
        print(json.dumps(g.plan(bodies, batch=True, expected_output=70), indent=1))
        return
    texts = run_batch(g, bodies, f"beam_{split}_judge_{arm}_{len(bodies)}")
    per = {}
    for (a, n), t in zip(pairs, texts):
        per.setdefault(a["questionId"], {"questionId": a["questionId"], "category": a["category"], "nuggets": []})
        per[a["questionId"]]["nuggets"].append({"nugget": n, "score": nugget_score(t), "raw": t})
    rows = read_jsonl(path)
    for v in per.values():
        scores = [x["score"] for x in v["nuggets"] if x["score"] is not None]
        v["score"] = round(statistics.mean(scores), 4) if scores else None
        v["pass"] = v["score"] is not None and v["score"] >= 0.5
        rows.append(v)
    write_jsonl(path, rows)
    print(f"BEAM-{split} {arm}: judged {len(per)} questions ({len(pairs)} rubric items); spent ${g.spent():.4f} of ${CAP}")


def cmd_report(split):
    out = {"split": split, "questions": len(load(split)), "reader": READER, "judge": JUDGE, "arms": {}}
    for arm in ("mem0prompt", "product", "mem0prompt_sonnet"):
        j = [x for x in read_jsonl(HERE / f"results/beam/{split}_judged_{arm}.jsonl") if x.get("score") is not None]
        if not j:
            continue
        cats = sorted({x["category"] for x in j})
        out["arms"][arm] = {
            "pass": sum(x["pass"] for x in j), "judged": len(j), "mean_score": round(statistics.mean(x["score"] for x in j), 4),
            "by_category": {c: {"pass": sum(x["pass"] for x in j if x["category"] == c),
                                "mean": round(statistics.mean(x["score"] for x in j if x["category"] == c), 3),
                                "n": sum(1 for x in j if x["category"] == c)} for c in cats}}
    (HERE / f"results/beam/{split}_summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) < 2:
        sys.exit(__doc__)
    split, cmd = a[0], a[1]
    if cmd == "answer":
        cmd_answer(split, a[2], "--plan" in a)
    elif cmd == "judge":
        cmd_judge(split, a[2], "--plan" in a)
    elif cmd == "report":
        cmd_report(split)
    else:
        sys.exit(__doc__)
