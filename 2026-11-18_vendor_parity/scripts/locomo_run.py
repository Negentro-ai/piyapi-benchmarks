"""LoCoMo-10 on PiyAPI under mem0's published protocol (github.com/mem0ai/memory-benchmarks, commit 4b61c5d, copied in
upstream_mem0/): categories 1-4 (1,540 questions), the last session's date as the reference date, mem0's LLM judge
prompt (lenient: one correct list item, dates within 14 days, durations within 50%).

Two answer arms over the same PiyAPI retrieval:
  mem0prompt  PiyAPI's /ask lean memories in mem0's answer prompt (their 7-step prompt, "ANSWER:" line kept)
  product     PiyAPI's own /ask prompt, as a customer gets it (system + user message, unchanged)
Both are judged with mem0's judge prompt. mem0 used gpt-5 as answerer and judge; this run uses Claude Haiku 5.5 for
both (cheap, through claude_guard), so the reader differs and is reported as such.

Stages (each resumable, each saved before the next):
  python3 benchmarks/vendor_parity/locomo_run.py ingest            # POST /api/v1/memories, namespaces lcm_conv0..9
  python3 benchmarks/vendor_parity/locomo_run.py contexts          # POST /api/v1/ask returnContextOnly per question
  python3 benchmarks/vendor_parity/locomo_run.py answer <arm> [--plan]
  python3 benchmarks/vendor_parity/locomo_run.py judge <arm> [--plan]
  python3 benchmarks/vendor_parity/locomo_run.py report
Env: PIY_BASE (default http://localhost:8020), VP_CAP (USD, default 4), VP_READER / VP_JUDGE, LOCOMO_LIMIT (questions).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import JUDGE, READER, ROOT, body, judge_body, repair_truncated, call, guard, parse_label, read_jsonl, run_batch, write_jsonl  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = ROOT / "benchmarks/data/locomo10.json"
WORK = HERE / "work" / "locomo"
RES = HERE / "results" / "locomo"
NS = os.environ.get("LOCOMO_NS", "lcm_conv")
CAP = float(os.environ.get("VP_CAP", "4"))
CATEGORY_NAMES = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop"}

_spec = importlib.util.spec_from_file_location("mem0_locomo_prompts", HERE / "upstream_mem0/benchmarks/locomo/prompts.py")
M = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M)  # type: ignore[union-attr]


# The original mem0 paper harness (mem0 commit aae5989, evaluation/prompts.py ANSWER_PROMPT_ZEP and
# metrics/llm_judge.py ACCURACY_PROMPT), as Supermemory's MemoryBench copies them verbatim
# (upstream_supermemory/src/benchmarks/locomo/prompts.ts): the J-score protocol Zep, Memobase and MemoryBench report.
_MB = (HERE / "upstream_supermemory/src/benchmarks/locomo/prompts.ts").read_text()


def _ts_string(name: str) -> str:
    """A single-quoted TypeScript string constant from prompts.ts, unescaped."""
    m = re.search(name + r" =\s*\n?\s*'((?:[^'\\]|\\.)*)'", _MB)
    assert m, name
    return m.group(1).encode().decode("unicode_escape").encode("latin-1").decode("utf-8")


PAPER_ANSWER = _ts_string("ANSWER_PROMPT")
PAPER_JUDGE = _ts_string("ACCURACY_PROMPT")


def parse_date(s: str):
    for fmt in ("%I:%M %p on %d %B, %Y", "%I:%M %p on %d %b, %Y"):
        try:
            return datetime.strptime(s, fmt).replace(tzinfo=timezone.utc)
        except (ValueError, TypeError):
            continue
    return None


def sessions(conv: dict):
    """(index, date string, turns) sorted by date, as mem0's get_sorted_sessions."""
    out = []
    for k in conv:
        if re.fullmatch(r"session_\d+", k):
            out.append((int(k.split("_")[1]), conv.get(f"{k}_date_time", ""), conv[k]))
    out.sort(key=lambda x: (parse_date(x[1]) or datetime(2000, 1, x[0], tzinfo=timezone.utc)))
    return out


def turn_text(t: dict) -> str:
    """A turn as mem0 writes it: the text, then the shared image's search query and caption."""
    text, blip, query = t.get("text", ""), t.get("blip_caption", ""), t.get("query", "")
    tag = (f"[Sharing image - query: {query}. The image shows: {blip}]" if query and blip else
           f"[Sharing image - query for: {query}]" if query else f"[Sharing image that shows: {blip}]" if blip else "")
    text = f"{text} {tag}".strip() if tag else text
    return f"{t.get('speaker', '')}: {text}" if text else ""


def chunks(conv: dict):
    """PiyAPI's benchmark chunking (as the LongMemEval release): 2 turns per memory plus the previous turn, each
    labelled with its session's date. Yields (content, event_time ISO, session index, session date string)."""
    for sidx, date_s, turns in sessions(conv):
        dt = parse_date(date_s)
        label = f"[Session from {dt.strftime('%Y-%m-%d')}]\n" if dt else ""
        lines = [x for x in (turn_text(t) for t in turns) if x]
        prev: list = []
        for i in range(0, len(lines), 2):
            cur = lines[i:i + 2]
            yield label + "\n".join(prev + cur), (dt.isoformat() if dt else None), sidx, date_s
            prev = cur[-1:]


def load():
    data = json.load(open(DATA))
    qs = []
    for ci, s in enumerate(data):
        ref = sessions(s["conversation"])[-1][1]
        for qi, qa in enumerate(s["qa"]):
            if qa.get("category") in CATEGORY_NAMES:
                qs.append({"qid": f"conv{ci}_q{qi}", "conv": ci, "category": qa["category"], "question": qa["question"],
                           "answer": str(qa.get("answer", "")), "evidence": qa.get("evidence", []), "reference_date": ref})
    limit = int(os.environ.get("LOCOMO_LIMIT", "0"))
    return data, (qs[:limit] if limit else qs)


def ns_count(ns: str) -> int:
    _, b, _ = call("get", f"/api/v1/memories?namespace={ns}&limit=1")
    return (b.get("pagination") or {}).get("total") or b.get("total") or len(b.get("memories") or [])


def cmd_ingest() -> None:
    data, _ = load()
    for ci, s in enumerate(data):
        ns = f"{NS}{ci}"
        cs = list(chunks(s["conversation"]))
        have = ns_count(ns)
        if have >= len(cs):
            print(f"{ns}: {have} memories already (expected {len(cs)})", flush=True)
            continue
        errs = []

        def one(c):
            content, et, sidx, date_s = c
            p = {"content": content, "namespace": ns, "memory_type": "conversation",
                 "metadata": {"session_id": str(sidx), "date": date_s, "benchmark": "locomo10"}}
            if et:
                p["event_time"] = et
            ikey = "lcm-" + hashlib.sha256(f"{ns}\x00{sidx}\x00{content}".encode()).hexdigest()[:48]
            code, _, _ = call("post", "/api/v1/memories", json=p, timeout=60 + len(content) // 500,
                              headers={"Idempotency-Key": ikey})
            if code not in (200, 201):
                errs.append((sidx, code))

        t0 = time.time()
        with ThreadPoolExecutor(4) as ex:
            list(ex.map(one, cs))
        print(f"{ns}: posted {len(cs)} chunks in {time.time() - t0:.0f}s, {len(errs)} errors {errs[:5]}", flush=True)


def cmd_contexts() -> None:
    _, qs = load()
    path = Path(os.environ["CTX_FILE"]) if os.environ.get("CTX_FILE") else WORK / "contexts.jsonl"
    done = {r["qid"]: r for r in read_jsonl(path)}
    todo = [q for q in qs if q["qid"] not in done]
    print(f"{len(done)} saved, {len(todo)} to fetch", flush=True)

    def one(q):
        d = parse_date(q["reference_date"])
        query = (f"Today is {d.strftime('%Y-%m-%d')}. " if d else "") + q["question"]
        code, b, dt = call("post", "/api/v1/ask", timeout=240,
                           json={"query": query, "namespace": f"{NS}{q['conv']}", "returnContextOnly": True,
                                 "contextMode": "lean", "noCache": True, "skipPhiSanitization": True})
        if code != 200:
            return None
        return {**q, "system": b.get("systemPrompt"), "user": b.get("userMessage"), "steps": b.get("steps"),
                "sources": [s.get("id") for s in (b.get("sources") or []) if isinstance(s, dict)],
                "tokens": b.get("tokensUsed"), "ms": round(dt * 1000)}

    rows = list(done.values())
    with ThreadPoolExecutor(4) as ex:
        for i, r in enumerate(ex.map(one, todo)):
            if r:
                rows.append(r)
            if (i + 1) % 100 == 0:
                write_jsonl(path, rows)
                print(f"  {i + 1}/{len(todo)}", flush=True)
    write_jsonl(path, rows)
    print(f"saved {len(rows)} contexts ({len(qs) - len(rows)} missing)", flush=True)


def memory_block(user: str) -> str:
    """The memories of a lean user message, without its closing 'Current date' and question lines."""
    i = user.rfind("\nCurrent date:")
    return (user[:i] if i >= 0 else user).strip()


def answer_body(arm: str, r: dict):
    if arm.startswith("product"):
        return body(READER, r["user"], system=r["system"] or "", max_tokens=1500)
    if arm == "paper":
        return body(READER, PAPER_ANSWER.replace("{{memories}}", memory_block(r["user"])).replace("{{question}}", r["question"]),
                    max_tokens=1000)
    # mem0's prompt, with PiyAPI's memories in place of mem0's list of extracted facts.
    prompt = M.ANSWER_GENERATION_PROMPT.format(memories=memory_block(r["user"]), question=r["question"],
                                               reference_date=r["reference_date"])
    return body(READER, prompt, max_tokens=3000)


def final_answer(arm: str, text: str) -> str:
    if arm.startswith("mem0prompt") and "ANSWER:" in text:
        return text.rsplit("ANSWER:", 1)[-1].strip()
    return text.strip()


def sample(rows: list) -> list:
    """LOCOMO_SAMPLE=N: a seeded sample of N questions in the same category proportions (all rows when unset)."""
    n = int(os.environ.get("LOCOMO_SAMPLE", "0"))
    if not n or n >= len(rows):
        return rows
    import random
    keep = set()
    for c in CATEGORY_NAMES:
        ids = sorted(r["qid"] for r in rows if r["category"] == c)
        k = round(n * len(ids) / len(rows))
        keep |= set(random.Random(f"locomo-sample-{c}-7").sample(ids, min(k, len(ids))))
    return [r for r in rows if r["qid"] in keep]


def cmd_answer(arm: str, plan: bool) -> None:
    ctx = sample(read_jsonl(Path(os.environ["CTX_FILE"]) if os.environ.get("CTX_FILE") else WORK / "contexts.jsonl"))
    path = RES / f"answers_{arm}.jsonl"
    done = {r["qid"] for r in read_jsonl(path) if r.get("answer_text")}
    todo = [r for r in ctx if r["qid"] not in done]
    bodies = [answer_body(arm, r) for r in todo]
    g = guard("vendor_locomo", CAP)
    if plan:
        print(json.dumps(g.plan(bodies, batch=True, expected_output=600 if arm == "mem0prompt" else 300), indent=1))
        return
    texts = run_batch(g, bodies, f"locomo_answer_{arm}_{len(bodies)}")
    rows = read_jsonl(path) + [{"qid": r["qid"], "category": r["category"], "question": r["question"],
                                "gold": r["answer"], "raw": t, "answer_text": final_answer(arm, t) if t else None,
                                "reader": READER} for r, t in zip(todo, texts)]
    write_jsonl(path, rows)  # saved before judging
    print(f"{arm}: {sum(1 for t in texts if t)} answered of {len(todo)}; spent ${g.spent():.4f} of ${CAP}", flush=True)
    fixed = {ctx[i]["qid"]: t for i, t in repair_truncated(g, ctx, lambda r: answer_body(arm, r), f"locomo_answer_{arm}").items()}
    if fixed:
        rows = read_jsonl(path)
        for x in rows:
            if x["qid"] in fixed:
                x["raw"], x["answer_text"], x["repaired"] = fixed[x["qid"]], final_answer(arm, fixed[x["qid"]]), True
        write_jsonl(path, rows)


def cmd_judge(arm: str, plan: bool) -> None:
    ans = [r for r in read_jsonl(RES / f"answers_{arm}.jsonl") if r.get("answer_text")]
    path = RES / f"judged_{arm}.jsonl"
    done = {r["qid"] for r in read_jsonl(path) if r.get("correct") is not None}
    todo = [r for r in ans if r["qid"] not in done]
    if arm == "paper":
        bodies = [judge_body(JUDGE, PAPER_JUDGE.replace("{question}", r["question"]).replace("{gold_answer}", r["gold"])
                       .replace("{generated_answer}", r["answer_text"])) for r in todo]
    else:
        bodies = [judge_body(JUDGE, M.get_judge_prompt(r["category"], r["question"], M.preprocess_answer(r["category"], r["gold"]),
                                                 r["answer_text"]), system=M.JUDGE_SYSTEM_PROMPT)
                  for r in todo]
    g = guard("vendor_locomo", CAP)
    if plan:
        print(json.dumps(g.plan(bodies, batch=True, expected_output=80), indent=1))
        return
    texts = run_batch(g, bodies, f"locomo_judge_{arm}_{len(bodies)}")
    rows = [r for r in read_jsonl(path) if r.get("correct") is not None] + [
        {"qid": r["qid"], "category": r["category"], "correct": parse_label(t), "judge_raw": t, "judge": JUDGE}
        for r, t in zip(todo, texts)]
    write_jsonl(path, rows)
    print(f"{arm}: judged {sum(1 for t in texts if t)} of {len(todo)}; spent ${g.spent():.4f} of ${CAP}", flush=True)


def cmd_report() -> None:
    ctx = {r["qid"]: r for r in read_jsonl(WORK / "contexts.jsonl")}
    _, qs = load()
    out = {"questions": len(qs), "contexts": len(ctx), "reader": READER, "judge": JUDGE,
           "context_tokens_median": statistics.median([r["tokens"] for r in ctx.values() if r.get("tokens")] or [0]),
           "context_ms_p50": statistics.median([r["ms"] for r in ctx.values()] or [0]), "arms": {}}
    for arm in ("mem0prompt", "product", "paper", "mem0prompt_sonnet"):
        j = read_jsonl(RES / f"judged_{arm}.jsonl")
        if not j:
            continue
        ok = [r for r in j if r["correct"] is not None]
        cat = {}
        for c, name in CATEGORY_NAMES.items():
            rows = [r for r in ok if r["category"] == c]
            cat[name] = {"correct": sum(r["correct"] for r in rows), "n": len(rows)}
        out["arms"][arm] = {"correct": sum(r["correct"] for r in ok), "judged": len(ok), "of": len(qs),
                            "unparsed": len(j) - len(ok), "by_category": cat}
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a:
        sys.exit(__doc__)
    if a[0] == "ingest":
        cmd_ingest()
    elif a[0] == "contexts":
        cmd_contexts()
    elif a[0] == "answer":
        cmd_answer(a[1], "--plan" in a)
    elif a[0] == "judge":
        cmd_judge(a[1], "--plan" in a)
    elif a[0] == "report":
        cmd_report()
    else:
        sys.exit(__doc__)
