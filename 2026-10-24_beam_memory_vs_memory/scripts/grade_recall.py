#!/usr/bin/env python3
"""Reproduce comparison A on any recall file: one reader, one hint-free prompt, one rubric judge.

Takes a recall file in past.dev's results.jsonl shape (one JSON object per line with questionId, conversationId,
category, question, asOf and recall.results = [{rank, occurredAt, content}]) or PiyAPI's released recall (same
shape plus `prompt.system` / `prompt.user`, the exact texts the reader saw). For every question it renders the
reader prompt, asks the reader, grades the answer with the rubric judge against the dataset's rubric, and writes
a results file with the answer, the judge's criterion scores and the prompt's md5.

Rendering is byte-identical to the PiyAPI harness (`foreign_recall_answer.ts`): items oldest first, each as
`<memory date="YYYY-MM-DD (Www)">text</memory>`, then `Current date:` and `Question:` lines; the md5 of
`system + "\\0" + user` equals the promptHash stored in the released result files, which `--verify-against` checks.

Usage
  python3 grade_recall.py RECALL.jsonl --out RESULTS.json --questions-dir benchmarks/data/beam/10M \\
      [--base-url https://api.openai.com/v1] [--api-key-env OPENAI_API_KEY] [--model gpt-4o-mini]
      [--judge-model MODEL] [--system-prompt prompts/lean_system_prompt.txt] [--rerender] [--no-temperature]
      [--reader-extra '{"reasoning_effort":"none"}'] [--concurrency 4] [--limit N] [--cats a,b]
  python3 grade_recall.py RECALL.jsonl --dry-run --verify-against lean_recall_<label>.json   # hashes only, no calls

Standard library only. MIT licence (PiyAPI).
"""
import argparse
import datetime
import gzip
import hashlib
import json
import math
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request

WEEKDAYS = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"]
LISTING = re.compile(r"\b(?:summar|overview|recap|in (?:chronological )?order|order in which|sequence|timeline|walk me through)", re.I)
JUDGE_SYSTEM = (
    "You are an expert impartial evaluation judge for the official ICLR 2026 BEAM benchmark.\n"
    "Evaluate whether the Candidate Answer demonstrates factual and semantic compliance with each RUBRIC CRITERION.\n"
    "Scoring Guidelines:\n"
    "- 1.0 (MET / Complete Compliance): The candidate answer fully complies with the factual, semantic, and numerical requirements of the criterion.\n"
    "- 0.5 (PARTIAL / Partial Compliance): The candidate answer partially complies or contains minor omissions without direct contradiction.\n"
    "- 0.0 (NOT_MET / No Compliance): The candidate answer fails to comply, asserts incorrect values, or completely omits required facts.\n"
    "Keep each criterion explanation to 1 short sentence. Return valid JSON only."
)


def with_weekday(iso):
    try:
        d = datetime.date.fromisoformat(iso)
    except ValueError:
        return iso
    return f"{iso} ({WEEKDAYS[(d.weekday() + 1) % 7]})"


def estimate_tokens(text):
    ascii_n = sum(1 for ch in text if ord(ch) < 128)
    return math.ceil(ascii_n / 4) + (len(text) - ascii_n)


def render_context(results):
    items = sorted(results, key=lambda r: str(r.get("occurredAt") or ""))
    blocks = []
    for r in items:
        date = str(r.get("occurredAt") or "")[:10]
        text = re.sub(r"\s*->->\s*[\d,]+\s*$", "", r["content"]).strip()
        attr = f' date="{with_weekday(date)}"' if re.fullmatch(r"\d{4}-\d{2}-\d{2}", date) else ""
        blocks.append(f"<memory{attr}>\n{text}\n</memory>")
    return "\n\n".join(blocks)


def reader_prompt(row, system_prompt, rerender):
    p = row.get("prompt")
    if p and not rerender and p.get("system") and p.get("user"):
        return p["system"], p["user"]
    today = str((row.get("recall") or {}).get("asOf") or row.get("asOf") or "")[:10]
    ctx = render_context((row.get("recall") or {}).get("results") or [])
    user = f"Memories (oldest first):\n\n{ctx or '(no matching memories)'}\n\nCurrent date: {with_weekday(today)}\nQuestion: {row['question']}"
    return system_prompt, user


def judge_user(cat, question, ideal, rubric, answer):
    items = "\n".join(f"{i + 1}. {r}" for i, r in enumerate(rubric))
    return (f"[BENCHMARK CATEGORY]: {cat}\n[QUESTION]: {question}\n\n[IDEAL GROUND TRUTH RESPONSE]:\n{ideal}\n\n"
            f"[OFFICIAL RUBRIC CRITERIA]:\n{items}\n\n[CANDIDATE ANSWER TO EVALUATE]:\n{answer}\n\n"
            "Return JSON in this exact structure:\n{\n  \"criteria\": [\n"
            "    { \"index\": 1, \"criterion\": \"...\", \"status\": \"MET\" | \"PARTIAL\" | \"NOT_MET\", \"score\": 1.0 | 0.5 | 0.0, \"explanation\": \"...\" }\n"
            "  ],\n  \"score\": number,\n  \"isPassed\": boolean,\n  \"judgeExplanation\": \"...\"\n}")


def parse_judge(raw):
    text = re.sub(r"^```(?:json)?\s*", "", (raw or "").strip(), flags=re.I)
    text = re.sub(r"\s*```$", "", text, flags=re.I).strip()
    for candidate in (text, text[text.find("{"): text.rfind("}") + 1] if "{" in text else ""):
        if not candidate:
            continue
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict) and isinstance(parsed.get("criteria"), list) and parsed["criteria"]:
            return parsed
    return None


def item_score(c):
    if isinstance(c.get("score"), (int, float)):
        return float(c["score"])
    return {"MET": 1.0, "PARTIAL": 0.5}.get(c.get("status"), 0.0)


class Client:
    def __init__(self, base_url, api_key, timeout=300):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    def chat(self, model, system, user, max_tokens, temperature, extra):
        body = {"model": model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "max_tokens": max_tokens}
        if temperature is not None:
            body["temperature"] = temperature
        body.update(extra or {})
        req = urllib.request.Request(f"{self.base_url}/chat/completions", data=json.dumps(body).encode("utf-8"),
                                     headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json",
                                              "User-Agent": "piyapi-grade-recall/1.0"})
        for attempt in range(6):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    data = json.loads(r.read().decode("utf-8"))
                msg = data["choices"][0]["message"]
                return str(msg.get("content") or ""), data.get("model", model), data.get("usage", {})
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", "replace")[:300]
                if e.code in (429, 500, 502, 503, 504, 529) and attempt < 5:
                    time.sleep(min(60, 3 * 2 ** attempt))
                    continue
                raise RuntimeError(f"http {e.code}: {detail}")
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                if attempt < 5:
                    time.sleep(min(60, 3 * 2 ** attempt))
                    continue
                raise RuntimeError(str(e))
        raise RuntimeError("gave up after retries")


def load_questions(questions_dir, conversation_id):
    path = os.path.join(questions_dir, str(conversation_id), "probing_questions.json")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recall")
    ap.add_argument("--out")
    ap.add_argument("--questions-dir", default="benchmarks/data/beam/10M")
    ap.add_argument("--base-url", default="https://api.openai.com/v1")
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY")
    ap.add_argument("--model", default="gpt-4o-mini")
    ap.add_argument("--judge-model")
    ap.add_argument("--system-prompt", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "prompts", "lean_system_prompt.txt"))
    ap.add_argument("--rerender", action="store_true", help="ignore prompt.system/user in the file and render from the items")
    ap.add_argument("--no-temperature", action="store_true", help="omit temperature (Claude 5 models reject it)")
    ap.add_argument("--reader-extra", default="{}", help='JSON merged into the reader request body, e.g. {"reasoning_effort":"none"}')
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--cats", default="")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--verify-against", help="a released lean_recall_*.json: compare prompt md5 per question")
    a = ap.parse_args()

    with open(a.system_prompt, encoding="utf-8") as f:
        system_prompt = f.read()
    opener = gzip.open if a.recall.endswith(".gz") else open
    with opener(a.recall, "rt", encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    cats = set(a.cats.split(",")) if a.cats else None
    rows = [r for r in rows if not cats or r["category"] in cats]
    if a.limit:
        rows = rows[: a.limit]

    prepared = []
    for r in rows:
        system, user = reader_prompt(r, system_prompt, a.rerender)
        md5 = hashlib.md5(f"{system}\0{user}".encode("utf-8")).hexdigest()
        prepared.append((r, system, user, md5))

    if a.verify_against:
        ref = json.load(open(a.verify_against, encoding="utf-8"))["rows"]
        stored = {(str(x["chatId"]), x["cat"], int(x["qIdx"])): x.get("promptHash") for x in ref}
        same = 0
        for r, _, _, md5 in prepared:
            key = (str(r["conversationId"]), r["category"], int(str(r["questionId"]).rsplit("_", 1)[1]))
            same += stored.get(key) == md5
        print(f"prompt md5 matches {os.path.basename(a.verify_against)}: {same} of {len(prepared)}")
    if a.dry_run:
        print(f"{len(prepared)} prompts; mean estimated tokens {sum(estimate_tokens(u) for _, _, u, _ in prepared) / max(1, len(prepared)):.0f}")
        return

    if not a.out:
        sys.exit("--out is required unless --dry-run")
    api_key = os.environ.get(a.api_key_env, "")
    if not api_key:
        sys.exit(f"set {a.api_key_env}")
    client = Client(a.base_url, api_key)
    judge_model = a.judge_model or a.model
    extra = json.loads(a.reader_extra)
    temperature = None if a.no_temperature else 0.0
    qcache, lock, out, done = {}, threading.Lock(), [None] * len(prepared), [0]

    def save():
        with lock:
            payload = {"recall": os.path.basename(a.recall), "model": a.model, "judgeModel": judge_model,
                       "baseUrl": a.base_url, "timestamp": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                       "rows": [x for x in out if x]}
            tmp = a.out + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=1)
            os.replace(tmp, a.out)

    def work(i):
        r, system, user, md5 = prepared[i]
        cid, cat, qidx = str(r["conversationId"]), r["category"], int(str(r["questionId"]).rsplit("_", 1)[1])
        with lock:
            if cid not in qcache:
                qcache[cid] = load_questions(a.questions_dir, cid)
        q = (qcache[cid].get(cat) or [None] * (qidx + 1))[qidx]
        row = {"questionId": r["questionId"], "chatId": cid, "cat": cat, "qIdx": qidx, "question": r["question"],
               "tokens": estimate_tokens(user), "promptHash": md5}
        if not q:
            row["notScored"] = "question not in the dataset directory"
        else:
            try:
                t0 = time.time()
                answer, served, usage = client.chat(a.model, system, user, 4000 if LISTING.search(r["question"]) else 1500, temperature, extra)
                row.update(answer=answer.strip(), readerModel=served, readerMs=int(1000 * (time.time() - t0)), readerUsage=usage)
                rubric = q.get("rubric") or []
                ideal = q.get("ideal_response") or q.get("ideal_answer") or q.get("answer") or ""
                verdict = None
                for _ in range(3):
                    raw, _, _ = client.chat(judge_model, JUDGE_SYSTEM, judge_user(cat, q["question"], ideal, rubric, row["answer"]), 4500, 0.0, {})
                    cand = parse_judge(raw)
                    if cand and len(cand["criteria"]) == len(rubric):
                        verdict = cand
                        break
                if verdict:
                    score = sum(item_score(c) for c in verdict["criteria"]) / len(verdict["criteria"])
                    row.update(score=score, isPassed=score >= 0.5, criteria=verdict["criteria"], judgeParsed=True, idealAnswer=ideal)
                else:
                    row.update(score=0.0, isPassed=False, criteria=[], judgeParsed=False, idealAnswer=ideal)
            except Exception as e:  # noqa: BLE001
                row["notScored"] = str(e)[:300]
        out[i] = row
        print(f"[chat {cid} | {cat} Q{qidx + 1}] {'NOT SCORED' if row.get('notScored') else ('PASS' if row.get('isPassed') else 'FAIL')} "
              f"{round(100 * row.get('score', 0))}%", flush=True)
        with lock:
            done[0] += 1
            n = done[0]
        if n % 10 == 0:
            save()

    nxt = [0]

    def worker():
        while True:
            with lock:
                i = nxt[0]
                nxt[0] += 1
            if i >= len(prepared):
                return
            work(i)

    threads = [threading.Thread(target=worker) for _ in range(max(1, min(a.concurrency, len(prepared))))]
    [t.start() for t in threads]
    [t.join() for t in threads]
    save()

    print(f"\n{'ability':26s} {'pass':>8s}  {'rubric':>6s}  {'tokens':>7s}")
    by = {}
    for x in out:
        if x:
            by.setdefault(x["cat"], []).append(x)
    for cat in sorted(by):
        xs = [x for x in by[cat] if not x.get("notScored")]
        p = sum(1 for x in xs if x.get("isPassed"))
        rub = 100 * sum(x.get("score", 0) for x in xs) / max(1, len(xs))
        tok = sum(x["tokens"] for x in by[cat]) / len(by[cat])
        print(f"{cat:26s} {p:3d}/{len(by[cat]):<4d} {rub:6.1f}  {tok:7.0f}")
    xs = [x for x in out if x and not x.get("notScored")]
    print(f"{'ALL':26s} {sum(1 for x in xs if x.get('isPassed')):3d}/{len(prepared):<4d} {100 * sum(x.get('score', 0) for x in xs) / max(1, len(xs)):6.1f}  "
          f"{sum(x['tokens'] for x in out if x) / max(1, len(prepared)):7.0f}   not scored {len(prepared) - len(xs)}")
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
