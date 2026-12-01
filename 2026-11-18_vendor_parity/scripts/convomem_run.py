"""ConvoMem (Salesforce, arXiv 2511.10523) on PiyAPI under Supermemory's MemoryBench protocol
(github.com/supermemoryai/memorybench, commit 063b86b, copied in upstream_supermemory/): the first pre-mixed file
(batched_000.json) of each of the six evidence categories (user 1_evidence, assistant_facts 1_evidence, changing
2_evidence, abstention 1_evidence, preference 1_evidence, implicit_connection 1_evidence: 2,843 questions), each
question with its own conversations as its haystack, judged with MemoryBench's type-specific judge prompts.

This run takes a seeded sample of CONVOMEM_PER_CAT questions per category (default 50: 300 questions), each loaded
into its own namespace. ConvoMem has no dates: a question's conversations get consecutive synthetic days (so a
"changing" question's later conversation is the newer one) and the question is asked the day after.

Arms (same retrieval): product = PiyAPI's /ask prompt as a customer gets it; memorybench = MemoryBench's default
answer prompt with PiyAPI's memories as its context. Reader and judge: Claude Haiku 5.5 through claude_guard
(MemoryBench's defaults are gpt-4o answering and a chosen judge).

  python3 benchmarks/vendor_parity/convomem_run.py ingest | contexts | answer <arm> [--plan] | judge <arm> [--plan] | report
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import JUDGE, READER, ROOT, body, judge_body, repair_truncated, call, guard, read_jsonl, run_batch, write_jsonl  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = ROOT / "benchmarks/data/convomem"
# CONVOMEM_TAG keeps a run apart (e.g. "_full" for all 2,843 questions with CONVOMEM_PER_CAT=100000).
TAG = os.environ.get("CONVOMEM_TAG", "")
WORK = HERE / "work" / f"convomem{TAG}"
RES = HERE / "results" / f"convomem{TAG}"
CAP = float(os.environ.get("VP_CAP", "2"))
PER_CAT = int(os.environ.get("CONVOMEM_PER_CAT", "50"))
CATS = ["user_evidence", "assistant_facts_evidence", "changing_evidence", "abstention_evidence",
        "preference_evidence", "implicit_connection_evidence"]
ALIAS = {"user_evidence": "user", "assistant_facts_evidence": "asst", "changing_evidence": "change",
         "abstention_evidence": "abstain", "preference_evidence": "pref", "implicit_connection_evidence": "implicit"}
DAY0 = datetime(2025, 3, 3, 9, 0, tzinfo=timezone.utc)

# MemoryBench src/prompts/defaults.ts, verbatim.
DEFAULT_JUDGE = """I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, you should also answer yes. If the response only contains a subset of the information required by the answer, answer no.

Respond with ONLY a JSON object:
{"score": 1, "label": "correct", "explanation": "..."} if the response contains the correct answer
{"score": 0, "label": "incorrect", "explanation": "..."} if the response does not contain the correct answer"""
ABSTENTION_JUDGE = """You are evaluating an abstention question. The correct answer is that the information was NOT in the conversation, so the system should abstain or say it doesn't know.

The hypothesis is CORRECT if the system correctly abstains, says "I don't know", indicates uncertainty, or explicitly states the information is not available. It is INCORRECT if the system makes up an answer or hallucinates.

Respond with ONLY a JSON object:
{"score": 1, "label": "correct", "explanation": "..."} if the system properly abstained
{"score": 0, "label": "incorrect", "explanation": "..."} if the system hallucinated an answer"""
UPDATE_JUDGE = """I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response contains some previous information along with an updated answer, the response should be considered as correct as long as the updated answer is the required answer.

Respond with ONLY a JSON object:
{"score": 1, "label": "correct", "explanation": "..."} if the response contains the correct answer
{"score": 0, "label": "incorrect", "explanation": "..."} if the response does not contain the correct answer"""
PREFERENCE_JUDGE = """I will give you a question, a rubric for desired personalized response, and a response from a model. Please answer yes if the response satisfies the desired response. Otherwise, answer no. The model does not need to reflect all the points in the rubric. The response is correct as long as it recalls and utilizes the user's personal information correctly.

Respond with ONLY a JSON object:
{"score": 1, "label": "correct", "explanation": "..."} if the response satisfies the rubric
{"score": 0, "label": "incorrect", "explanation": "..."} if the response does not satisfy the rubric"""


def judge_prompt(cat: str, question: str, truth: str, hyp: str) -> str:
    """MemoryBench src/judges/base.ts buildJudgePrompt for a question type."""
    sp = (ABSTENTION_JUDGE if "abstention" in cat else UPDATE_JUDGE if "changing" in cat
          else PREFERENCE_JUDGE if "preference" in cat else DEFAULT_JUDGE)
    label = "Rubric" if "preference" in cat else "Ground Truth Answer"
    return f"{sp}\n\nQuestion: {question}\n{label}: {truth}\nSystem's Hypothesis: {hyp}"


def answer_prompt_memorybench(question: str, context: str, qdate: str) -> str:
    """MemoryBench src/prompts/defaults.ts buildDefaultAnswerPrompt (context: PiyAPI's memory block)."""
    return f"""You are a question-answering system. Based on the retrieved context below, answer the question.

Question: {question}
Question Date: {qdate or "Not specified"}

Retrieved Context (raw JSON from memory provider):
{context}

Instructions:
- The context above is the raw JSON response from a memory search API
- Extract relevant information from the JSON to answer the question
- Consider any temporal/date information present in the data
- If the context contains enough information, provide a clear, concise answer
- If the context does not contain enough information, respond with "I don't know"
- Base your answer ONLY on the provided context

Answer:"""


def parse_mb(text):
    """MemoryBench parseJudgeResponse: correct when score is 1 or label is 'correct'."""
    if not text:
        return None
    s, e = text.find("{"), text.rfind("}")
    if s >= 0 and e > s:
        try:
            p = json.loads(text[s:e + 1])
            return p.get("score") == 1 or str(p.get("label", "")).lower() == "correct"
        except ValueError:
            pass
    low = text.lower()
    return '"correct"' in low and '"incorrect"' not in low


def load():
    qs = []
    for cat in CATS:
        items = [it for tc in json.load(open(DATA / f"{cat}.json")) for it in tc.get("evidenceItems", [])]
        idx = sorted(random.Random(f"convomem-{cat}-7").sample(range(len(items)), min(PER_CAT, len(items))))
        for i in idx:
            it = items[i]
            qs.append({"qid": f"{ALIAS[cat]}_{i}", "category": cat, "question": it["question"], "answer": it["answer"],
                       "conversations": [c["messages"] for c in it["conversations"]],
                       "evidence": it.get("message_evidences", [])})
    return qs


def chunks(convs):
    """2 messages per memory plus the previous one (the benchmark chunking), conversation k on day k."""
    for k, msgs in enumerate(convs):
        day = DAY0 + timedelta(days=k)
        lines = [f"{'User' if m['speaker'].lower() == 'user' else 'Assistant'}: {m['text'].strip()}"
                 for m in msgs if m.get("text", "").strip()]
        prev: list = []
        for i in range(0, len(lines), 2):
            cur = lines[i:i + 2]
            yield f"[Session from {day.strftime('%Y-%m-%d')}]\n" + "\n".join(prev + cur), day.isoformat(), k
            prev = cur[-1:]


def ns(q) -> str:
    return f"cvm_{q['qid']}"


def cmd_ingest() -> None:
    qs = load()
    errs = []
    todo = []
    for q in qs:
        _, b, _ = call("get", f"/api/v1/memories?namespace={ns(q)}&limit=1")
        if not ((b.get("pagination") or {}).get("total") or len(b.get("memories") or [])):
            todo += [(q, c) for c in chunks(q["conversations"])]

    def one(x):
        q, (content, et, k) = x
        p = {"content": content, "namespace": ns(q), "memory_type": "conversation", "event_time": et,
             "metadata": {"session_id": str(k), "benchmark": "convomem"}}
        ikey = "cvm-" + hashlib.sha256(f"{ns(q)}\x00{k}\x00{content}".encode()).hexdigest()[:48]
        code, _, _ = call("post", "/api/v1/memories", json=p, timeout=90, headers={"Idempotency-Key": ikey})
        if code not in (200, 201):
            errs.append((ns(q), code))

    t0 = time.time()
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(one, todo))
    print(f"{len(qs)} questions, posted {len(todo)} chunks in {time.time() - t0:.0f}s, {len(errs)} errors {errs[:5]}")


def qdate(q) -> str:
    return (DAY0 + timedelta(days=len(q["conversations"]))).strftime("%Y-%m-%d")


def cmd_contexts() -> None:
    qs = load()
    path = WORK / "contexts.jsonl"
    done = {r["qid"]: r for r in read_jsonl(path)}
    todo = [q for q in qs if q["qid"] not in done]

    def one(q):
        code, b, dt = call("post", "/api/v1/ask", timeout=240,
                           json={"query": f"Today is {qdate(q)}. {q['question']}", "namespace": ns(q),
                                 "returnContextOnly": True, "contextMode": "lean", "noCache": True,
                                 "skipPhiSanitization": True})
        if code != 200:
            return None
        r = {k: v for k, v in q.items() if k != "conversations"}
        return {**r, "qdate": qdate(q), "system": b.get("systemPrompt"), "user": b.get("userMessage"),
                "steps": b.get("steps"), "ms": round(dt * 1000)}

    rows = list(done.values())
    with ThreadPoolExecutor(4) as ex:
        rows += [r for r in ex.map(one, todo) if r]
    write_jsonl(path, rows)
    print(f"saved {len(rows)} contexts of {len(qs)}")


def memory_block(user: str) -> str:
    i = user.rfind("\nCurrent date:")
    return (user[:i] if i >= 0 else user).strip()


def answer_body(arm, r):
    if arm == "product":
        return body(READER, r["user"], system=r["system"] or "", max_tokens=1500)
    return body(READER, answer_prompt_memorybench(r["question"], memory_block(r["user"]), r["qdate"]), max_tokens=1000)


def cmd_answer(arm, plan):
    ctx = read_jsonl(WORK / "contexts.jsonl")
    path = RES / f"answers_{arm}.jsonl"
    done = {r["qid"] for r in read_jsonl(path) if r.get("answer_text")}
    todo = [r for r in ctx if r["qid"] not in done]
    bodies = [answer_body(arm, r) for r in todo]
    g = guard("vendor_convomem", CAP)
    if plan:
        print(json.dumps(g.plan(bodies, batch=True, expected_output=250), indent=1))
        return
    texts = run_batch(g, bodies, f"convomem_answer_{arm}_{len(bodies)}")
    rows = read_jsonl(path) + [{"qid": r["qid"], "category": r["category"], "question": r["question"],
                                "gold": r["answer"], "answer_text": (t or "").strip() or None, "reader": READER}
                               for r, t in zip(todo, texts)]
    write_jsonl(path, rows)
    print(f"{arm}: {sum(1 for t in texts if t)} answered of {len(todo)}; spent ${g.spent():.4f} of ${CAP}")
    fixed = {ctx[i]["qid"]: t for i, t in repair_truncated(g, ctx, lambda r: answer_body(arm, r), f"convomem_answer_{arm}").items()}
    if fixed:
        rows = read_jsonl(path)
        for x in rows:
            if x["qid"] in fixed:
                x["answer_text"], x["repaired"] = fixed[x["qid"]].strip(), True
        write_jsonl(path, rows)


def cmd_judge(arm, plan):
    ans = [r for r in read_jsonl(RES / f"answers_{arm}.jsonl") if r.get("answer_text")]
    path = RES / f"judged_{arm}.jsonl"
    done = {r["qid"] for r in read_jsonl(path) if r.get("correct") is not None}
    todo = [r for r in ans if r["qid"] not in done]
    bodies = [judge_body(JUDGE, judge_prompt(r["category"], r["question"], r["gold"], r["answer_text"]))
              for r in todo]
    g = guard("vendor_convomem", CAP)
    if plan:
        print(json.dumps(g.plan(bodies, batch=True, expected_output=80), indent=1))
        return
    texts = run_batch(g, bodies, f"convomem_judge_{arm}_{len(bodies)}")
    rows = [r for r in read_jsonl(path) if r.get("correct") is not None] + [
        {"qid": r["qid"], "category": r["category"], "correct": parse_mb(t), "judge_raw": t, "judge": JUDGE}
        for r, t in zip(todo, texts)]
    write_jsonl(path, rows)
    print(f"{arm}: judged {sum(1 for t in texts if t)} of {len(todo)}; spent ${g.spent():.4f} of ${CAP}")


def cmd_report():
    ctx = read_jsonl(WORK / "contexts.jsonl")
    out = {"questions": len(load()), "per_category": PER_CAT, "reader": READER, "judge": JUDGE,
           "context_chars4_median": statistics.median([len(r["user"] or "") // 4 for r in ctx] or [0]),
           "context_ms_p50": statistics.median([r["ms"] for r in ctx] or [0]), "arms": {}}
    for arm in ("product", "memorybench", "memorybench_sonnet"):
        j = read_jsonl(RES / f"judged_{arm}.jsonl")
        if not j:
            continue
        ok = [r for r in j if r["correct"] is not None]
        out["arms"][arm] = {"correct": sum(r["correct"] for r in ok), "judged": len(ok),
                            "by_category": {ALIAS[c]: {"correct": sum(r["correct"] for r in ok if r["category"] == c),
                                                       "n": sum(1 for r in ok if r["category"] == c)} for c in CATS}}
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a:
        sys.exit(__doc__)
    {"ingest": cmd_ingest, "contexts": cmd_contexts, "report": cmd_report}.get(a[0], lambda: None)()
    if a[0] == "answer":
        cmd_answer(a[1], "--plan" in a)
    elif a[0] == "judge":
        cmd_judge(a[1], "--plan" in a)
