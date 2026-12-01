"""Shared pieces of the vendor-parity runs (LoCoMo, ConvoMem, ...): the PiyAPI server, the guarded Claude reader and
judge, and small file helpers. Standard library + requests only.

Every paid call goes through benchmarks/harness/claude_guard.py (disk cache, ledger cap, Batch API at half price).
Results are written to disk right after each paid stage, before anything that can fail (feedback-paid-runs-save-first).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks" / "harness"))
import claude_guard  # noqa: E402

BASE = os.environ.get("PIY_BASE", "http://localhost:8020")
KEY = json.load(open(ROOT / "benchmarks/longmemeval/live_cost_eval/out/key.json"))["key"]
S = requests.Session()
S.headers.update({"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"})

READER = os.environ.get("VP_READER", "claude-haiku-5-5")
JUDGE = os.environ.get("VP_JUDGE", "claude-haiku-5-5")


def call(method: str, path: str, timeout: float = 120, **kw: Any):
    """One API call with retries on 429/503 and network errors. Returns (status, json, seconds)."""
    for attempt in range(5):
        t = time.time()
        try:
            r = S.request(method, BASE + path, timeout=timeout, **kw)
        except requests.RequestException:
            time.sleep(2 * (attempt + 1))
            continue
        if r.status_code in (429, 503):
            time.sleep(int(r.headers.get("Retry-After", 3)))
            continue
        try:
            return r.status_code, r.json(), time.time() - t
        except ValueError:
            return r.status_code, {"raw": r.text[:300]}, time.time() - t
    return None, {}, 0.0


def guard(name: str, cap_usd: float) -> claude_guard.ClaudeGuard:
    """The guarded Claude client for one experiment; its cache and ledger live in benchmarks/results/claude_runs.
    VP_GUARD names another run directory (one ledger and cap shared by several runs, e.g. a paid reader trial)."""
    os.environ.setdefault("ANTHROPIC_KEY_FILE", str(Path.home() / ".config/piyapi/anthropic.key"))
    os.environ.setdefault("ANTHROPIC_WORKSPACE_ID", "wrkspc_01SuEX7ZeHV8koVcNucGSU59")
    name = os.environ.get("VP_GUARD", name)
    return claude_guard.ClaudeGuard(str(ROOT / "benchmarks/results/claude_runs" / name), cap_usd, label=name)


# Answer budget override (VP_ANSWER_MAX_TOKENS) and batch size (VP_BATCH_CHUNK): the guard reserves every request's
# worst case (all of max_tokens) until a batch settles, so a large batch of an expensive model can exceed a small cap
# that the expected cost fits; smaller batches settle one after another.
ANSWER_MAX = int(os.environ.get("VP_ANSWER_MAX_TOKENS", "0"))
BATCH_CHUNK = int(os.environ.get("VP_BATCH_CHUNK", "0"))
MAX_REFUSAL_RATE = float(os.environ.get("VP_MAX_REFUSAL_RATE", "0.1"))


def body(model: str, user: str, system: str = "", max_tokens: int = 1500, effort: Optional[str] = None) -> Dict[str, Any]:
    # No temperature: the 5.5 models reject it ("`temperature` is deprecated for this model"; every request of the
    # first ConvoMem batch failed on it, nothing billed).
    if ANSWER_MAX and not effort and model == READER:
        max_tokens = ANSWER_MAX
    b: Dict[str, Any] = {"model": model, "max_tokens": max_tokens, "messages": [{"role": "user", "content": user}]}
    if system:
        b["system"] = system
    # Haiku 5.5 thinks by default; a judge given 400 tokens spent all of them thinking and wrote no verdict (20 of 300
    # ConvoMem judgments). Judges run at low effort with room to spare (output_config.effort, as the product sends it).
    if effort:
        b["output_config"] = {"effort": effort}
    return b


def judge_body(model: str, user: str, system: str = "") -> Dict[str, Any]:
    return body(model, user, system=system, max_tokens=1500, effort="low")


def run_batch(g: claude_guard.ClaudeGuard, bodies: List[Dict[str, Any]], name: str) -> List[Optional[str]]:
    """Answers in the order of `bodies` (None where a batch request failed). Prints the plan first."""
    if not bodies:
        return []
    res: Dict[str, Any] = {}
    step = BATCH_CHUNK or len(bodies)
    for i in range(0, len(bodies), step):
        part = g.batch(bodies[i:i + step], name if step == len(bodies) else f"{name}_c{i // step}")
        res.update(part)
        # A run of refusals can get a model suspended for the whole organization (17 Nov: 100 Sonnet refusals of
        # mem0's "write out your thinking" prompt, then model_access_suspended). Stop before sending more.
        refused = sum(1 for r in part.values() if (r.message or {}).get("stop_reason") == "refusal")
        if refused >= 3 and refused > MAX_REFUSAL_RATE * len(part):
            raise RuntimeError(f"{name}: {refused} of {len(part)} replies were refusals; stopping before the next batch")
    return [(res[claude_guard.request_key(b)].text if claude_guard.request_key(b) in res else None) for b in bodies]


def stop_reason(g: claude_guard.ClaudeGuard, b: Dict[str, Any]) -> Optional[str]:
    """The cached reply's stop_reason for a request, or None when it was never answered."""
    m = g.cached(b)
    return m.get("stop_reason") if m else None


def repair_truncated(g: claude_guard.ClaudeGuard, items: List[Any], make_body, name: str, budget: int = 12000) -> Dict[int, str]:
    """Answers cut off at max_tokens (Haiku 5.5 thinks first, so a small budget can end before or inside the answer),
    asked again with `budget` output tokens. Returns {index in items: new text} for the ones that now finished."""
    idx = [i for i, it in enumerate(items) if stop_reason(g, make_body(it)) == "max_tokens"]
    if not idx:
        return {}
    bodies = []
    for i in idx:
        b = dict(make_body(items[i]))
        b["max_tokens"] = budget
        bodies.append(b)
    texts = run_batch(g, bodies, f"{name}_repair_{len(bodies)}")
    print(f"{name}: {len(idx)} answers had stopped at max_tokens; re-asked with {budget}", flush=True)
    return {i: t for i, t in zip(idx, texts) if t}


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    # split("\n"), not splitlines(): JSON text may hold U+2028 / U+2029 unescaped (written with ensure_ascii=False),
    # and splitlines() breaks a record there (found 19 Nov on LongMemEval contexts).
    return [json.loads(l) for l in path.read_text().split("\n") if l.strip()]


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


def parse_label(text: Optional[str]) -> Optional[bool]:
    """A judge's JSON {"label": "CORRECT"|"WRONG"} (also when wrapped in prose or a code fence)."""
    if not text:
        return None
    t = text.strip()
    start, end = t.find("{"), t.rfind("}")
    if start >= 0 and end > start:
        try:
            label = str(json.loads(t[start:end + 1]).get("label", "")).upper()
            if label in ("CORRECT", "WRONG"):
                return label == "CORRECT"
        except ValueError:
            pass
    up = t.upper()
    if "CORRECT" in up and "WRONG" not in up:
        return True
    if "WRONG" in up and "CORRECT" not in up:
        return False
    return None
