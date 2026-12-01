"""Answer-session coverage of LongMemEval temporal-reasoning questions (no LLM).

For each temporal question (abstention ones left out): send the context-only /ask the final configuration used
("Today is <question date>. <question>", lean, noCache) to a server on the piyapi_lme_full copy, save the context,
and count the answer sessions whose text appears in it (the first 160 normalised characters of any turn).
Compares with the saved 12 Nov contexts (out/ctx/final1112_L_<qid>.json). The server is the lme-full launch entry
(piyapi_lme_full; port, Redis db and an empty response cache of your choosing). Measured 18 Nov: the 19 questions that
missed a session got the same contexts from the code of that day.

  BASE=http://localhost:8019 TAG=cur python3 benchmarks/vendor_parity/lme_temporal_coverage.py
  ONLY=missing  (just the questions that missed a session in the saved contexts)
"""
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
LME = os.path.join(os.path.dirname(HERE), "longmemeval")
OUT = f"{LME}/live_cost_eval/out"
BASE = os.environ.get("BASE", "http://localhost:8019")
TAG = os.environ.get("TAG", "cur")
SAVE = f"{HERE}/work/lme_tr_ctx"
os.makedirs(SAVE, exist_ok=True)
KEY = json.load(open(f"{OUT}/key.json"))["key"]
PREFIX = json.load(open(f"{OUT}/full500_prefix_map.json"))
norm = lambda x: re.sub(r"\s+", " ", x.lower()).strip()
data = [q for q in json.load(open(f"{LME}/data/longmemeval_s_cleaned.json"))
        if q["question_type"] == "temporal-reasoning" and not q["question_id"].endswith("_abs")]


def lme_date(s):
    m = re.match(r"(\d{4})/(\d{2})/(\d{2})", s or "")
    return f"{m.group(1)}-{m.group(2)}-{m.group(3)}" if m else ""


def missing(q, text):
    ctx = norm(text)
    out = []
    for sid, date, sess in zip(q["haystack_session_ids"], q["haystack_dates"], q["haystack_sessions"]):
        if sid not in q["answer_session_ids"]:
            continue
        heads = [norm(t.get("content", ""))[:160] for t in sess]
        if not any(len(h) > 20 and h in ctx for h in heads):
            out.append(date[:10])
    return out


def fetch(q):
    d = lme_date(q["question_date"])
    query = (f"Today is {d}. " if d else "") + q["question"]
    ns = PREFIX[q["question_id"]] + q["question_id"]
    for _ in range(3):
        r = requests.post(BASE + "/api/v1/ask", timeout=300, headers={"Authorization": f"Bearer {KEY}"},
                          json={"query": query, "namespace": ns, "returnContextOnly": True, "skipPhiSanitization": True,
                                "noCache": True, "contextMode": "lean"})
        if r.status_code == 200:
            b = r.json()
            c = {k: b.get(k) for k in ("systemPrompt", "userMessage", "sources")}
            json.dump(c, open(f"{SAVE}/{TAG}_{q['question_id']}.json", "w"))
            return c
    raise RuntimeError(f"{q['question_id']}: /ask {r.status_code} {r.text[:200]}")


old = {q["question_id"]: json.load(open(f"{OUT}/ctx/final1112_L_{q['question_id']}.json")) for q in data}
if os.environ.get("ONLY") == "missing":
    data = [q for q in data if missing(q, old[q["question_id"]]["userMessage"])]
with ThreadPoolExecutor(int(os.environ.get("QPAR", 2))) as ex:
    new = dict(zip([q["question_id"] for q in data], ex.map(fetch, data)))
judged = {x["qid"]: x["correct"] for x in map(json.loads, open(
    f"{HERE}/results/longmemeval/judged_product.jsonl"))}
rows = []
for q in data:
    qid = q["question_id"]
    mo, mn = missing(q, old[qid]["userMessage"]), missing(q, new[qid]["userMessage"] or "")
    to, tn = len(old[qid]["userMessage"]) // 4, len(new[qid]["userMessage"] or "") // 4
    rows.append({"qid": qid, "missing_old": mo, "missing_new": mn, "tok_old": to, "tok_new": tn, "correct_old": judged.get(qid)})
full = lambda k: sum(1 for r in rows if not r[k])
print(f"{len(rows)} temporal questions: all answer sessions present  saved {full('missing_old')}  now {full('missing_new')}")
print(f"median context tokens  saved {sorted(r['tok_old'] for r in rows)[len(rows) // 2]}  now {sorted(r['tok_new'] for r in rows)[len(rows) // 2]}")
for r in rows:
    if r["missing_old"] != r["missing_new"]:
        print(" ", r["qid"], "saved missing", r["missing_old"], "-> now", r["missing_new"], "| judged", r["correct_old"])
json.dump(rows, open(f"{HERE}/work/lme_temporal_coverage_{TAG}.json", "w"), indent=1)
