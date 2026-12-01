"""Live end-to-end eval of PiyAPI against LongMemEval-S, with Claude Opus 5.5 cost math.

Talks to a running PiyAPI server exactly like a customer: POST /api/v1/memories to ingest,
POST /api/v1/ask (returnContextOnly) to get the context a customer would send to their LLM.
The same reader + judge (Baseten DeepSeek-V4-Flash, 4 keys round-robin, LongMemEval rubric)
grades every arm, including the full-history baseline.

Usage:  python3 eval.py run      # ingest if needed, query, read, judge -> out/results.jsonl
        python3 eval.py report   # tables + Opus 5.5 cost
Env:    PIY_BASE (default http://localhost:8000), NS_PREFIX (default r7_), QPAR (default 3),
        Control arms (MemDelta): run a second server with LEAN_RANDOM_BASELINE=true (random retrieval) or the
        verbatim-RAG env set (see docs/RETRIEVAL_TUNING.md) and point an ARMS_JSON arm at it with "_base".
        RESULTS (results file name in out/, default results.jsonl), ARMS (comma list, default D,D12k,L),
        FULL_FROM (results file whose FULL answers are reused instead of re-reading 105K tokens),
        SEED (default 7), N_PER (questions per category, default 5), EXCLUDE_SEED (comma list of earlier seeds
        whose questions are left out: a held-out set), SKIP_FULL (don't read the full history),
        CATEGORIES (comma list: run only these question types of the sample)
        QIDS_FILE (json list or one id per line: run exactly these questions, no sampling),
        PREFIX_MAP (json file {question_id: namespace prefix}; questions not in it use NS_PREFIX),
        NO_INGEST=1 (a question whose namespace is empty is skipped instead of ingested),
        INGEST_VERIFY (default on: refuse to score a namespace missing chunks; =repair re-posts them; =0 off),
        SKIP_JUDGE=1 (save answers with correct=None; grade them later, e.g. with the official judge)
"""
import hashlib, itertools, json, os, random, re, statistics as st, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
import requests
from openai import OpenAI

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "../../.."))
OUT = os.path.join(HERE, "out")
DATA = os.path.join(ROOT, "benchmarks/longmemeval/data/longmemeval_s_cleaned.json")
BASE = os.environ.get("PIY_BASE", "http://localhost:8000")
PREFIX = os.environ.get("NS_PREFIX", "r7_")
# The full 500 live under several prefixes (r7_ ... r13_): PREFIX_MAP gives each question its own.
PREFIX_MAP = json.load(open(os.environ["PREFIX_MAP"])) if os.environ.get("PREFIX_MAP") else {}
RESULTS = os.path.join(OUT, os.environ.get("RESULTS", "results.jsonl"))
_RES = os.environ.get("RESULTS", "results.jsonl")
CTX_TAG = "" if _RES == "results.jsonl" else _RES.rsplit(".", 1)[0] + "_"  # keeps per-run context dumps apart
os.makedirs(os.path.join(OUT, "ctx"), exist_ok=True)

sys.path.insert(0, os.path.join(ROOT, "benchmarks/longmemeval"))
from run_stratified import build_chunks, parse_lme_date  # noqa: E402  (repo's own chunker)

KEY = json.load(open(os.path.join(OUT, "key.json")))["key"]
S = requests.Session()
S.headers.update({"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"})

ENV = {}
for _l in open(os.path.join(ROOT, ".env")):
    if _l.startswith(("BASETEN_", "OPENROUTER_", "GROQ_", "GEMINI_")) and "=" in _l:
        _k, _v = _l.rstrip("\n").split("=", 1)
        ENV[_k] = _v.strip().strip('"')
# A non-empty variable in the environment wins over .env, so one run can point a role at another endpoint
# (e.g. BASETEN_BASE_URL=http://127.0.0.1:8787/v1 for benchmarks/harness/claude_openai_proxy.py).
for _k, _v in os.environ.items():
    if _k.startswith(("BASETEN_", "OPENROUTER_", "GROQ_", "GEMINI_")) and _v:
        ENV[_k] = _v
# ── LLM providers ────────────────────────────────────────────────────────────
# Every key of every configured provider is used, round-robin, with per-key rate-limit rests.
# Reader and judge are picked per role:  EVAL_READER=groq:openai/gpt-oss-120b
#                                        EVAL_JUDGE=openrouter:nvidia/nemotron-3-ultra-550b-a55b:free
# (legacy: LLM_PROVIDER=baseten|openrouter picks one model for both roles.)
PROVIDERS = {
    "groq": ("https://api.groq.com/openai/v1", ENV.get("GROQ_API_KEYS") or "", None),
    "openrouter": ("https://openrouter.ai/api/v1", ENV.get("OPENROUTER_API_KEYS") or "", None),
    # Google AI Studio, OpenAI-compatible surface; free tier, low per-key RPM.
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", ENV.get("GEMINI_API_KEYS") or "", None),
    "baseten": (ENV.get("BASETEN_BASE_URL") or "", ENV.get("BASETEN_API_KEYS") or "", None),
}
# Free tiers only unless EVAL_ALLOW_PAID=1: a role model must look like a free or open model.
_FREE_MODEL = re.compile(r"(:free$|gpt-oss|qwen|nemotron|llama|deepseek|kimi|glm|mistral|gemma|gemini-[\w.-]*flash)", re.I)
# At most this many in-flight requests per provider, whatever QPAR is (EVAL_PROVIDER_CONCURRENCY=groq:4,gemini:2,...).
_CONC = {"groq": 4, "openrouter": 4, "gemini": 2, "baseten": 4}
for _kv in os.environ.get("EVAL_PROVIDER_CONCURRENCY", "").split(","):
    if ":" in _kv:
        _n, _c = _kv.split(":", 1)
        _CONC[_n.strip()] = max(1, int(_c))
_sem = {n: threading.Semaphore(_CONC.get(n, 4)) for n in PROVIDERS}

_LEGACY = os.environ.get("LLM_PROVIDER")
if _LEGACY == "openrouter":
    _m = os.environ.get("OPENROUTER_MODEL", "deepseek/deepseek-v4-flash-0731")
    _default = f"openrouter:{_m}"
    PROVIDERS["openrouter"] = (PROVIDERS["openrouter"][0], PROVIDERS["openrouter"][1],
                               {"provider": {"order": os.environ.get("OPENROUTER_PROVIDERS", "baseten,deepinfra,streamlake").split(","), "allow_fallbacks": False}})
elif _LEGACY == "baseten":
    _default = f"baseten:{ENV.get('BASETEN_MODEL', '')}"
else:
    # Reader: one model, served by every provider that has it (same model, so paired comparisons stay
    # paired); judge: an independent model first, the reader's model as fallback. Comma lists are
    # tried round-robin per request and skipped when all their keys rest or the request is too large.
    _default = "groq:openai/gpt-oss-120b"
ROLE_MODEL = {"reader": os.environ.get("EVAL_READER", _default),
              "judge": os.environ.get("EVAL_JUDGE", "gemini:gemini-3-flash-preview,groq:openai/gpt-oss-120b")}
for _role, _spec in ROLE_MODEL.items():
    for _pm in _spec.split(","):
        _prov, _, _model = _pm.strip().partition(":")
        if _prov not in PROVIDERS:
            raise SystemExit(f"{_role}: unknown provider {_prov!r} in {_pm!r}")
        if not _FREE_MODEL.search(_model) and os.environ.get("EVAL_ALLOW_PAID") != "1":
            raise SystemExit(f"{_role}: {_model!r} does not look like a free model; set EVAL_ALLOW_PAID=1 to use it")
MODEL = f"reader={ROLE_MODEL['reader']} judge={ROLE_MODEL['judge']}"
_role_rr = {r: itertools.count() for r in ROLE_MODEL}


class _Key:
    def __init__(self, provider, key):
        self.provider, self.rest_until = provider, 0.0
        base, _, extra = PROVIDERS[provider]
        self.client = OpenAI(api_key=key, base_url=base, max_retries=0, timeout=180)
        self.extra = extra


_pools = {}
for _name, (_base, _keys, _extra) in PROVIDERS.items():
    _pools[_name] = [_Key(_name, k.strip()) for k in _keys.split(",") if k.strip() and _base]
_lock = threading.Lock()
_rr = {n: itertools.count() for n in PROVIDERS}


def _pick(provider):
    """Next usable key of the provider (skips keys resting after a 429)."""
    with _lock:
        pool = _pools[provider]
        for _ in range(len(pool)):
            k = pool[next(_rr[provider]) % len(pool)]
            if time.time() >= k.rest_until:
                return k
        if not pool:
            raise RuntimeError(f"no healthy {provider} keys left")
        soonest = min(pool, key=lambda k: k.rest_until)
        if soonest.rest_until - time.time() > 120:
            raise RuntimeError(f"all {provider} keys rate-limited for >120s")
        return soonest


def chat(role="reader", **kw):
    """Chat completion for a role; returns the response (see chat_with_model for the model used)."""
    return chat_with_model(role, **kw)[0]


def chat_with_model(role="reader", **kw):
    """Chat completion for a role, rotating providers and keys. Returns (response, "provider:model").
    The role's provider:model list is tried round-robin per request; a provider whose keys all rest,
    or that answers 413 (request too large for its tier), is skipped for this request. Within a
    provider every key is rotated; 429 rests the key for Retry-After (default 20 s), a cap (>120 s)
    drops it for the run, 401/402/403 drops it; 5xx and network errors back off and retry. Raises after
    12 failed attempts."""
    from openai import APIStatusError, APIConnectionError, APITimeoutError
    options = [pm.strip() for pm in ROLE_MODEL[role].split(",") if pm.strip()]
    start = next(_role_rr[role])
    skipped = set()
    delay = 2.0
    last = None
    for attempt in range(12):
        usable = [o for o in options if o not in skipped] or options
        pm = usable[(start + attempt) % len(usable)]
        provider, model = pm.split(":", 1)
        body = {}
        if "gpt-oss" in model and provider == "groq":
            body["reasoning_effort"] = os.environ.get("REASONING_EFFORT", "medium")
        try:
            k = _pick(provider)
        except RuntimeError as e:
            last = e
            skipped.add(pm)
            if len(skipped) >= len(options):
                skipped.clear()
                time.sleep(delay); delay = min(delay * 2, 60)
            continue
        wait = k.rest_until - time.time()
        if wait > 0:
            time.sleep(min(wait, 60))
        extra = {**(k.extra or {}), **body}
        try:
            with _sem[provider]:
                r = k.client.chat.completions.create(model=model, **({"extra_body": extra} if extra else {}), **kw)
            return r, pm
        except APIStatusError as e:
            last = e
            # A restricted organization (e.g. Groq "restricted because of overdue payment") answers 400:
            # the key will not recover during a run, so drop it like an auth/billing failure.
            if e.status_code in (401, 402, 403) or (e.status_code == 400 and "restricted" in str(e).lower()):
                with _lock:
                    if k in _pools[provider]:
                        _pools[provider].remove(k)
                print(f"[{provider}] key dropped ({e.status_code}); {len(_pools[provider])} left", flush=True)
                continue
            if e.status_code == 413 or (e.status_code == 400 and "too large" in str(e).lower()):
                skipped.add(pm)  # this provider's tier cannot take a request this size; use another
                continue
            if e.status_code == 429:
                ra = (getattr(e, "response", None) and e.response.headers.get("retry-after")) or "20"
                try:
                    secs = float(ra)
                except ValueError:
                    secs = 20.0
                if secs > 120:  # daily/hourly cap: drop the key for this run instead of sleeping on it
                    with _lock:
                        if k in _pools[provider]:
                            _pools[provider].remove(k)
                    print(f"[{provider}] key capped for {int(secs)}s; dropped, {len(_pools[provider])} left", flush=True)
                    continue
                k.rest_until = time.time() + secs
                continue
            time.sleep(delay); delay = min(delay * 2, 60)
        except (APIConnectionError, APITimeoutError) as e:
            last = e
            time.sleep(delay); delay = min(delay * 2, 60)
    raise RuntimeError(f"{role} ({ROLE_MODEL[role]}): giving up after 12 attempts: {last}")


# ── PiyAPI calls ─────────────────────────────────────────────────────────────
def call(method, path, timeout=180, base=None, **kw):
    for attempt in range(4):
        t = time.time()
        try:
            r = S.request(method, (base or BASE) + path, timeout=timeout, **kw)
        except requests.RequestException:
            time.sleep(2 * (attempt + 1)); continue
        if r.status_code in (429, 503):
            time.sleep(int(r.headers.get("Retry-After", 3))); continue
        try:
            return r.status_code, r.json(), time.time() - t
        except ValueError:
            return r.status_code, {"raw": r.text[:300]}, time.time() - t
    return None, {}, 0.0


def ingest(item, ns):
    have = call("get", f"/api/v1/memories?namespace={ns}&limit=1")[1]
    total = (have.get("pagination") or {}).get("total") or have.get("total") or len(have.get("memories") or [])
    if total:
        return 0
    if os.environ.get("NO_INGEST"):
        raise RuntimeError(f"{ns}: namespace is empty and NO_INGEST is set; not ingesting")
    errs = []

    def one(c):
        content, event_time, sidx = c
        p = {"content": content, "namespace": ns, "memory_type": "conversation",
             "metadata": {"session_id": str(sidx), "date": item["haystack_dates"][sidx]}}
        if event_time:
            p["event_time"] = event_time
        # A flat 60 s lost 21 chunks to client timeouts on a loaded machine (2026-10-18, all long chunks
        # under load; the server accepted every one on a later post). Long chunks embed more turns, so the
        # timeout grows with the content: 31,852 characters get about 2 minutes.
        # One Idempotency-Key per chunk (the same on every resend, here and in a later run): a resend after a
        # client timeout gets the first create's response back instead of creating it again.
        ikey = "lme-" + hashlib.sha256(f"{ns}\x00{sidx}\x00{content}".encode()).hexdigest()[:48]
        code, _, _ = call("post", "/api/v1/memories", json=p, timeout=60 + len(content) // 500,
                          headers={"Idempotency-Key": ikey})
        if code not in (200, 201):
            errs.append((sidx, code))

    with ThreadPoolExecutor(4) as ex:
        list(ex.map(one, build_chunks(item["haystack_sessions"], item["haystack_dates"], 2)))
    if errs:
        # The namespace is now partial, and a re-run skips non-empty namespaces: repair it with
        # ingest_check.py (--repair posts exactly the missing chunks).
        print(f"{ns}: {len(errs)} chunk(s) failed (session, status): {sorted(errs, key=str)}", flush=True)
    return len(errs)


# ── reader / judge ───────────────────────────────────────────────────────────
# The product's hosted reader runs at temperature 0 (aiModeSwitch buildTemperatureParam); before
# 2026-10-09 this harness left it at the provider default, which measured a noisier reader than the
# product uses (same 120 lean contexts: 108/120 at the default vs 112/120 at 0).
# EVAL_READER_TEMPERATURE=default restores the old behaviour.
_READER_TEMP = os.environ.get("EVAL_READER_TEMPERATURE", "0")


def read(system, user):
    temp = {} if _READER_TEMP == "default" else {"temperature": float(_READER_TEMP)}
    # An empty reply is a provider or reasoning-budget failure, not a wrong answer: 8 of 41 judged
    # misses in the 2026-10-11 free-reader runs were empty strings. Retry, then record it as
    # reader_empty so the summary can report it apart from accuracy.
    retries = int(os.environ.get("EVAL_EMPTY_RETRIES", "2"))
    answer, in_tok, out_tok = "", 0, 0
    used = ""
    for attempt in range(retries + 1):
        r, used = chat_with_model("reader", max_tokens=6000, messages=[{"role": "system", "content": system}, {"role": "user", "content": user}], **temp)
        answer = (r.choices[0].message.content or "").strip()
        in_tok, out_tok = r.usage.prompt_tokens, r.usage.completion_tokens
        if answer:
            break
    return {"answer": answer, "in_tok": in_tok, "out_tok": out_tok, "reader_empty": not answer, "reader_model": used}


def full_prompt(item):
    parts = ["I will give you several history chats between you and a user. "
             "Please answer the question based on the relevant chat history.\n\nHistory Chats:\n"]
    for i, (sess, date) in enumerate(zip(item["haystack_sessions"], item["haystack_dates"])):
        parts.append(f"\n### Session {i + 1}:\nSession Date: {date}\nSession Content:\n")
        parts.extend(f"{t['role']}: {t['content']}\n" for t in sess)
    parts.append(f"\nCurrent Date: {item['question_date']}\nQuestion: {item['question']}\nAnswer:")
    return "".join(parts)


def judge(item, resp):  # LongMemEval official rubric (condensed)
    q, gold, t = item["question"], item["answer"], item["question_type"]
    if item["question_id"].endswith("_abs"):
        p = (f"I will give you an unanswerable question, an explanation, and a response from a model. Please answer yes "
             f"if the model correctly identifies the question as unanswerable. The model could say that the information "
             f"is incomplete, or some other information is given but the asked information is not.\n\nQuestion: {q}\n\n"
             f"Explanation: {gold}\n\nModel Response: {resp}\n\nDoes the model correctly identify the question as "
             f"unanswerable? Answer yes or no only.")
    elif t == "single-session-preference":
        p = (f"I will give you a question, a rubric for desired personalized response, and a response from a model. Please "
             f"answer yes if the response satisfies the desired response. Otherwise, answer no. The model does not need to "
             f"reflect all the points in the rubric. The response is correct as long as it recalls and utilizes the user's "
             f"personal information correctly.\n\nQuestion: {q}\n\nRubric: {gold}\n\nModel Response: {resp}\n\nIs the model "
             f"response correct? Answer yes or no only.")
    else:
        extra = {"temporal-reasoning": " In addition, do not penalize off-by-one errors for the number of days. If the "
                 "question asks for the number of days/weeks/months, etc., and the model makes off-by-one errors (e.g., "
                 "predicting 19 days when the answer is 18), the model's response is still correct.",
                 "knowledge-update": " If the response contains some previous information along with an updated answer, "
                 "the response should be considered as correct as long as the updated answer is the required answer."}.get(t, "")
        p = (f"I will give you a question, a correct answer, and a response from a model. Please answer yes if the response "
             f"contains the correct answer. Otherwise, answer no. If the response is equivalent to the correct answer or "
             f"contains all the intermediate steps to get the correct answer, you should also answer yes. If the response "
             f"only contains a subset of the information required by the answer, answer no.{extra}\n\nQuestion: {q}\n\n"
             f"Correct Answer: {gold}\n\nModel Response: {resp}\n\nIs the model response correct? Answer yes or no only.")
    if os.environ.get("SKIP_JUDGE"):
        return None
    r = chat("judge", max_tokens=2000, messages=[{"role": "user", "content": p}])
    v = re.sub(r"<[^>]+>", " ", r.choices[0].message.content or "").strip().lower()
    return v.startswith("yes")


# ── evidence recall ──────────────────────────────────────────────────────────
norm = lambda s: re.sub(r"\s+", " ", s.lower()).strip()


def recall(item, blob):
    ev = [norm(t["content"]) for s in item["haystack_sessions"] for t in s if t.get("has_answer")]
    if not ev:
        return None
    b = norm(blob)
    hit = sum(1 for e in ev if any(e[i:i + 120] in b for i in range(0, max(1, len(e) - 120), 200)))
    return hit / len(ev)


def _draw(d, n_per, seed):
    rnd = random.Random(seed); by = {}
    for x in d:
        by.setdefault(x["question_type"], []).append(x)
    return [x for k in sorted(by) for x in rnd.sample(by[k], n_per)]


def sample(n_per=None):
    """N_PER questions per category (default 5). EXCLUDE_SEED takes a comma list of earlier seeds
    (each drawn at 5 per category, in order) whose questions are left out: a held-out set."""
    n_per = int(os.environ.get("N_PER", 5)) if n_per is None else n_per
    d = json.load(open(DATA))
    for seed in [s for s in os.environ.get("EXCLUDE_SEED", "").split(",") if s]:
        seen = {x["question_id"] for x in _draw(d, 5, int(seed))}
        d = [x for x in d if x["question_id"] not in seen]
    drawn = _draw(d, n_per, int(os.environ.get("SEED", 7)))
    cats = [c for c in os.environ.get("CATEGORIES", "").split(",") if c]
    return [x for x in drawn if x["question_type"] in cats] if cats else drawn


ALL_ARMS = {"D": {"contextMode": "full"}, "D12k": {"contextMode": "full", "maxContextTokens": 12000}, "L": {"contextMode": "lean"}}
ARMS = {a: ALL_ARMS[a] for a in os.environ.get("ARMS", "D,D12k,L").split(",") if a}
if os.environ.get("ARMS_JSON"):  # ad-hoc arms, e.g. '{"L15":{"contextMode":"lean","topK":15}}'
    ARMS = json.loads(os.environ["ARMS_JSON"])
NO_LLM = bool(os.environ.get("NO_LLM"))  # retrieval-only run: recall + context tokens, no reader/judge
FULL_FROM = {}
if os.environ.get("FULL_FROM"):
    FULL_FROM = {r["qid"]: r["FULL"] for r in map(json.loads, open(os.path.join(OUT, os.environ["FULL_FROM"])))}


def server_read(query, ns, extra, cfg, base):
    """Hosted answer path with a per-call key from the pool: cfg = {"provider": "groq", "model": "...",
    "baseUrl": "https://api.groq.com/openai/v1"}. Upstream 429/5xx rotate the key."""
    provider = cfg["provider"]
    last = None
    for attempt in range(6):
        k = _pick(provider)
        wait = k.rest_until - time.time()
        if wait > 0:
            time.sleep(min(wait, 60))
        with _sem[provider]:
            code, b, dt = call("post", "/api/v1/ask", timeout=300, base=base,
                               json={"query": query, "namespace": ns, "skipPhiSanitization": True, "noCache": True, **extra,
                                     "provider": cfg.get("provider", "openai"), "model": cfg["model"],
                                     "providerKey": k.client.api_key, "baseUrl": cfg.get("baseUrl")})
        if code == 200 and isinstance(b, dict) and (b.get("answer") or "").strip():
            return {"answer": b["answer"].strip(), "in_tok": int(b.get("tokensUsed") or 0), "out_tok": 0,
                    "reader_empty": False, "reader_model": f"{provider}:{cfg['model']} (server)", "latency_s": round(dt, 2),
                    "deep": b.get("deep")}
        last = (code, (json.dumps(b) if isinstance(b, dict) else str(b))[:160])
        if code == 429 or (code and code >= 500) or code is None:
            k.rest_until = time.time() + 20
            continue
        if code == 200:  # empty answer: provider failure, try another key
            continue
        break
    raise RuntimeError(f"server answer failed for {ns}: {last}")


def run_one(item):
    qid = item["question_id"]
    ns = PREFIX_MAP.get(qid, PREFIX) + qid
    t0 = time.time()
    out = {"qid": qid, "type": item["question_type"], "ingest_errors": ingest(item, ns)}
    out["ingest_s"] = round(time.time() - t0, 1)
    if out["ingest_errors"]:
        raise RuntimeError(f"{ns}: {out['ingest_errors']} chunks failed to ingest; not scoring this question")
    # Every question's stored namespace is checked chunk by chunk (ingest_check.py) before scoring, so a namespace
    # left partial by an earlier run is caught (a re-run skips non-empty namespaces; on 26 Oct 2026, 10 of the r9-r11
    # namespaces scored earlier were found short, one by 36 chunks). The check reads the database with psql
    # (DATABASE_URL, else the repo .env): point it at the database behind PIY_BASE. INGEST_VERIFY=repair also
    # re-posts the missing chunks to PIY_BASE, then checks again; INGEST_VERIFY=0 turns the check off.
    if os.environ.get("INGEST_VERIFY", "1") not in ("", "0"):
        import ingest_check as ic
        chunks = list(build_chunks(item["haystack_sessions"], item["haystack_dates"], 2))
        miss = ic.missing_chunks(chunks, ic.stored_rows(ic.db_url(), ns))
        if miss and os.environ.get("INGEST_VERIFY") == "repair":
            os.environ.setdefault("PIY_BASE", BASE)
            ic.repair(item, ns, miss)
            miss = ic.missing_chunks(chunks, ic.stored_rows(ic.db_url(), ns))
        out["ingest_missing"] = len(miss)
        if miss:
            raise RuntimeError(f"{ns}: {len(miss)} chunk(s) missing from the stored namespace; not scoring this question")
    d = (parse_lme_date(item.get("question_date", "")) or "")[:10]
    query = (f"Today is {d}. " if d else "") + item["question"]
    for arm, extra in ARMS.items():
        extra = dict(extra)
        base = extra.pop("_base", None)  # per-arm server, e.g. two instances differing only in an env flag
        # "_answer": the SERVER's reader answers (needed for contextMode "deep", whose search loop runs
        # server-side). The arm names a provider from the pool; a key is rotated in per request and sent
        # as a per-call BYOK key. Recall still comes from a context-only call with the same options.
        server_answer = extra.pop("_answer", None)
        code, b, dt = call("post", "/api/v1/ask", timeout=240, base=base,
                           # noCache: the 30-minute response cache could otherwise hand back a context built
                           # earlier (by another server or build) for the same query and namespace.
                           json={"query": query, "namespace": ns, "returnContextOnly": True, "skipPhiSanitization": True,
                                 "noCache": True,
                                 **{k: v for k, v in extra.items() if k != "contextMode" or not server_answer},
                                 **({"contextMode": "lean"} if server_answer else {})})
        if code != 200:
            raise RuntimeError(f"/ask returned {code} for {qid} ({arm}); not scoring this question")
        b = b if isinstance(b, dict) else {}
        blob = (b.get("context") or "") + "\n".join(s.get("content", "") for s in b.get("sources") or [])
        json.dump({k: b.get(k) for k in ("systemPrompt", "userMessage", "sources", "degraded")},
                  open(os.path.join(OUT, "ctx", f"{CTX_TAG}{arm}_{qid}.json"), "w"))
        if NO_LLM:
            # Retrieval-only scoring: evidence recall and context size, no reader/judge calls.
            prompt = (b.get("systemPrompt") or "") + "\n" + (b.get("userMessage") or "")
            res = {"answer": "", "in_tok": len(prompt) // 4, "out_tok": 0}
        elif server_answer:
            res = server_read(query, ns, extra, server_answer, base)
            dt = res.pop("latency_s", dt)
        else:
            res = read(b.get("systemPrompt") or "", b.get("userMessage") or item["question"])
        out[arm] = dict(res, status=code, latency_s=round(dt, 2), n_sources=len(b.get("sources") or []),
                        recall=recall(item, blob), degraded=bool(b.get("degraded")), abstained=bool(b.get("abstained")),
                        empty=not b.get("userMessage"), correct=None if NO_LLM else judge(item, res["answer"]))
    if os.environ.get("SKIP_FULL") or NO_LLM:
        out["FULL"] = {"correct": None, "in_tok": 0, "out_tok": 0, "answer": ""}
    elif qid in FULL_FROM:
        out["FULL"] = FULL_FROM[qid]
    else:
        res = read("You are a helpful assistant with long-term memory of your past conversations with this user.", full_prompt(item))
        out["FULL"] = dict(res, correct=judge(item, res["answer"]))
    return out


def run():
    items = sample()
    if os.environ.get("QIDS"):  # restrict to already-ingested questions (no sampling, no ingestion of new namespaces)
        want = {q.strip() for q in os.environ["QIDS"].split(",") if q.strip()}
        d = json.load(open(DATA))
        items = [x for x in d if x["question_id"] in want]
    if os.environ.get("QIDS_FILE"):  # an explicit list (json list, or one id per line), in dataset order
        raw = open(os.environ["QIDS_FILE"]).read()
        want = set(json.loads(raw)) if raw.lstrip().startswith("[") else {l.strip() for l in raw.splitlines() if l.strip()}
        items = [x for x in json.load(open(DATA)) if x["question_id"] in want]
        if len(items) != len(want):
            raise SystemExit(f"QIDS_FILE: {len(want) - len(items)} id(s) not in the dataset")
    done = {json.loads(l)["qid"] for l in open(RESULTS)} if os.path.exists(RESULTS) else set()
    todo = [x for x in items if x["question_id"] not in done]
    print(f"{len(items)} sampled, {len(todo)} to run", flush=True)
    def safe(item):
        # One question failing (e.g. a chunk that would not ingest) must not stop the run: it is
        # left unscored, reported, and picked up by the next run (results are resumable).
        try:
            return run_one(item)
        except Exception as e:  # noqa: BLE001
            print(f"SKIPPED {item['question_id']}: {e}", flush=True)
            return None

    with ThreadPoolExecutor(int(os.environ.get("QPAR", 3))) as ex:
        for o in ex.map(safe, todo):
            if o is None:
                continue
            with open(RESULTS, "a") as f:
                f.write(json.dumps(o) + "\n")
            print(o["qid"], o["type"], {a: (o[a]["correct"], o[a]["in_tok"]) for a in ("FULL", *ARMS)}, flush=True)


# ── report ───────────────────────────────────────────────────────────────────
IN, OUTP, CREAD, CWRITE = 4e-6, 20e-6, 0.20e-6, 5e-6  # Claude Opus 5.5 list prices per token


def report():
    try:
        import tiktoken
        enc = tiktoken.get_encoding("o200k_base")
    except ImportError:  # tokenizer not installed for this interpreter: ~4 chars/token is within a few % for English prose
        class _Approx:
            @staticmethod
            def encode(t):
                return [0] * (len(t) // 4)
        enc = _Approx()
    R = [json.loads(l) for l in open(RESULTS)]
    n, types = len(R), sorted({r["type"] for r in R})

    def sys_tok(arm, r):
        c = json.load(open(os.path.join(OUT, "ctx", f"{CTX_TAG}{arm}_{r['qid']}.json")))
        return len(enc.encode(c.get("systemPrompt") or "")) if arm in ("D", "D12k") else 0  # static => prompt-cacheable

    def cost(arm, r):
        x = r[arm]; s = min(sys_tok(arm, r), x["in_tok"]) if arm != "FULL" else 0
        return s * CREAD + (x["in_tok"] - s) * IN + x["out_tok"] * OUTP

    names = {"FULL": "Full history (no memory layer)", "D": "PiyAPI /ask contextMode=full",
             "D12k": "PiyAPI /ask maxContextTokens=12000", "L": "PiyAPI /ask contextMode=lean"}
    names = {a: nm for a, nm in names.items() if a in R[0]}
    print(f"n={n} LongMemEval-S questions, {len(types)} categories; reader+judge {MODEL}\n")
    print(f"{'arm':38}{'acc':>6}" + "".join(f"{t.replace('single-session-', 'ss-')[:12]:>14}" for t in types))
    for a, nm in names.items():
        acc = sum(r[a]["correct"] for r in R)
        print(f"{nm:38}{100 * acc / n:>5.0f}%" + "".join(
            f"{sum(r[a]['correct'] for r in R if r['type'] == t):>11}/{sum(r['type'] == t for r in R)} " for t in types))
    base = st.mean(cost("FULL", r) for r in R)
    print(f"\n{'arm':38}{'in tok':>8}{'Opus$/q':>9}{'saving':>8}{'$/correct':>10}{'p50 lat':>9}{'recall':>8}")
    for a, nm in names.items():
        c = st.mean(cost(a, r) for r in R); acc = sum(r[a]["correct"] for r in R) / n
        lat = f"{st.median(r[a]['latency_s'] for r in R):.1f}s" if a != "FULL" else "-"
        rc = [r[a]["recall"] for r in R if a != "FULL" and r[a]["recall"] is not None]
        print(f"{nm:38}{st.mean(r[a]['in_tok'] for r in R):>8.0f}{c:>9.4f}{100 * (1 - c / base):>7.0f}%"
              f"{c / max(acc, 1e-9):>10.4f}{lat:>9}{(f'{100 * st.mean(rc):.0f}%' if rc else '-'):>8}")
    print("\nFull history WITH Opus prompt caching (N questions per warm session over the same history):")
    for N in (1, 3, 10):
        c = st.mean((r["FULL"]["in_tok"] * CWRITE + (N - 1) * r["FULL"]["in_tok"] * CREAD) / N + r["FULL"]["out_tok"] * OUTP for r in R)
        print(f"  N={N:<3} ${c:.4f}/question")
    print(f"\nempty/degraded contexts: " + ", ".join(f"{a}: {sum(r[a]['empty'] for r in R)}/{sum(r[a]['degraded'] for r in R)}" for a in ARMS)
          + f"; ingest errors {sum(r['ingest_errors'] for r in R)}")


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1] if len(sys.argv) > 1 else "run"]()
