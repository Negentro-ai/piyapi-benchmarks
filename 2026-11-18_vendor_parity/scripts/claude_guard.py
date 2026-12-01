"""
Guarded, cost-capped Claude calls for experiments (paid: use only with the user's approval and a cap).

Every paid Claude test goes through this module so that money is spent once, counted exactly and never
past the cap:

  * Response cache: a request identical to an earlier one (model, system, messages, every parameter) is
    answered from disk for $0. Re-running an analysis, a judge or a crashed run costs nothing.
  * Ledger: every paid call is appended to <run_dir>/ledger.jsonl with its usage and price before the
    caller sees the answer. The cap is the ledger total, so it holds across restarts and separate runs
    that share a run_dir.
  * Exact preflight: input tokens come from the free count_tokens endpoint. A call starts only if what
    is spent, plus the worst case of calls in flight, plus its own worst case (all of max_tokens) fits
    under the cap. `plan()` prices a whole set of requests before anything is spent.
  * Batch API (half price): requests go in one batch whose id is saved before polling, so a crash never
    submits it twice; results land in the cache and the ledger.
  * Failure accounting: a timeout or a server error after the request was sent may still be billed; its
    worst case is written to the ledger (status "maybe_billed"), so the cap stays conservative.
  * The key is read from a file outside the repo (ANTHROPIC_KEY_FILE) and never logged or stored.
    ANTHROPIC_WORKSPACE_ID is sent as anthropic-workspace-id for keys not scoped to a workspace.

Prices (USD per million tokens) follow src/services/ai/modelPricing.ts; Batch API calls are billed at
half. Cache writes are 1.25x input (5-minute), cache reads as listed.

CLI:
  python3 benchmarks/harness/claude_guard.py spent  <run_dir>            # what the ledger says was spent
  python3 benchmarks/harness/claude_guard.py check                       # free: does the key work?
Standard library only.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

API = "https://api.anthropic.com/v1"
VERSION = "2023-06-01"

# USD per million tokens: input, output, cache read. Haiku 5.5 has a dearer card over 100K prompt tokens.
PRICES: Dict[str, Tuple[float, float, float]] = {
    "claude-opus-5-5": (4.0, 20.0, 0.20),
    "claude-sonnet-5-5": (2.0, 10.0, 0.10),
    "claude-haiku-5-5": (0.10, 0.50, 0.01),
    "claude-opus-4-8": (5.0, 25.0, 0.50),
    "claude-sonnet-4-6": (3.0, 15.0, 0.30),
    "claude-haiku-4-5": (1.0, 5.0, 0.10),
}
LONG_PROMPT: Dict[str, Tuple[int, Tuple[float, float, float]]] = {
    "claude-haiku-5-5": (100_000, (0.50, 2.50, 0.05)),
}
BATCH_DISCOUNT = 0.5
# transport errors raised before anything was sent (the request cannot have been billed)
NOT_SENT = re.compile(r"nodename nor servname|getaddrinfo|Name or service not known|Temporary failure in name resolution|Connection refused|\[Errno (?:8|61)\]")


def card(model: str, prompt_tokens: int) -> Tuple[float, float, float]:
    """The price card for a model and prompt size (refuses unknown models: no guessing on paid runs)."""
    if model not in PRICES:
        raise ValueError(f"no price for {model!r}; add it to PRICES (from modelPricing.ts) first")
    if model in LONG_PROMPT and prompt_tokens > LONG_PROMPT[model][0]:
        return LONG_PROMPT[model][1]
    return PRICES[model]


def price(model: str, usage: Dict[str, Any], batch: bool = False) -> float:
    """USD for one response's usage block (Anthropic shape)."""
    inp = int(usage.get("input_tokens") or 0)
    read = int(usage.get("cache_read_input_tokens") or 0)
    write = int(usage.get("cache_creation_input_tokens") or 0)
    out = int(usage.get("output_tokens") or 0)
    i, o, r = card(model, inp + read + write)
    usd = (inp * i + read * r + write * i * 1.25 + out * o) / 1e6
    return usd * (BATCH_DISCOUNT if batch else 1.0)


def worst_case(model: str, input_tokens: int, max_tokens: int, batch: bool = False) -> float:
    """The most a request can cost: all input uncached, all of max_tokens used."""
    i, o, _ = card(model, input_tokens)
    return (input_tokens * i + max_tokens * o) / 1e6 * (BATCH_DISCOUNT if batch else 1.0)


def request_key(body: Dict[str, Any]) -> str:
    """Cache key: the whole request, canonical JSON."""
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class CapReached(Exception):
    """The call would take the run past its cap; nothing was sent."""


class ApiError(Exception):
    def __init__(self, status: int, body: str):
        super().__init__(f"Anthropic API {status}: {body[:300]}")
        self.status = status


Transport = Callable[[str, str, Optional[Dict[str, Any]], float], Tuple[int, str]]


def _headers() -> Dict[str, str]:
    path = os.environ.get("ANTHROPIC_KEY_FILE")
    if not path:
        raise SystemExit("Set ANTHROPIC_KEY_FILE to a file (outside the repo) that holds the key")
    raw = Path(path).read_text().strip()
    # The file may hold just the key, or "x-api-key: <key>" header lines.
    key = raw
    for line in raw.splitlines():
        if line.lower().startswith("x-api-key:"):
            key = line.split(":", 1)[1].strip()
    h = {"x-api-key": key, "anthropic-version": VERSION, "content-type": "application/json"}
    ws = os.environ.get("ANTHROPIC_WORKSPACE_ID")
    if ws:
        h["anthropic-workspace-id"] = ws
    return h


def urllib_transport(method: str, url: str, body: Optional[Dict[str, Any]], timeout: float) -> Tuple[int, str]:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers=_headers())
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(errors="replace")


@dataclass
class Result:
    message: Dict[str, Any]
    cost_usd: float
    cached: bool

    @property
    def text(self) -> str:
        return "".join(b.get("text", "") for b in self.message.get("content", []) if b.get("type") == "text")


class ClaudeGuard:
    """See the module docstring. One instance per run directory (thread-safe within a process)."""

    def __init__(self, run_dir: str, cap_usd: float, transport: Transport = urllib_transport, label: str = ""):
        if cap_usd <= 0:
            raise ValueError("cap_usd must be > 0")
        self.dir = Path(run_dir)
        (self.dir / "cache").mkdir(parents=True, exist_ok=True)
        self.ledger = self.dir / "ledger.jsonl"
        self.cap = cap_usd
        self.http = transport
        self.label = label
        self._lock = threading.Lock()
        self._reserved = 0.0
        self._counts: Optional[Dict[str, int]] = None
        # identical requests in flight at the same time (a client's retry of a slow call) share one paid call
        self._inflight: Dict[str, threading.Event] = {}

    # ── ledger ──
    def spent(self) -> float:
        if not self.ledger.exists():
            return 0.0
        return sum(json.loads(l)["cost_usd"] for l in self.ledger.read_text().splitlines() if l.strip())

    def _log(self, **row: Any) -> None:
        row.setdefault("ts", time.strftime("%Y-%m-%dT%H:%M:%S"))
        row.setdefault("label", self.label)
        with self.ledger.open("a") as f:
            f.write(json.dumps(row) + "\n")
            f.flush()
            os.fsync(f.fileno())

    # ── cache ──
    def _cache_path(self, key: str) -> Path:
        return self.dir / "cache" / f"{key}.json"

    def cached(self, body: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        p = self._cache_path(request_key(body))
        return json.loads(p.read_text()) if p.exists() else None

    def _store(self, body: Dict[str, Any], message: Dict[str, Any]) -> None:
        p = self._cache_path(request_key(body))
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(message))
        tmp.replace(p)

    # ── free endpoints ──
    def count_tokens(self, body: Dict[str, Any]) -> int:
        """Exact input tokens (free endpoint), remembered in <run_dir>/counts.json.
        CLAUDE_GUARD_ESTIMATE_TOKENS=1 (opt-in): estimate locally instead, high (one token per 3 characters of the
        request JSON; English runs ~3.5-4), without a call. The endpoint is rate limited to ~2 requests a second, which
        made counting the slowest step of large runs (8,500 requests ~70 minutes, 18 Nov). Only reservations and plan()
        use the count; the ledger always records what was billed, so the cap still holds."""
        q = {k: body[k] for k in ("model", "system", "messages", "tools", "thinking") if k in body}
        if os.environ.get("CLAUDE_GUARD_ESTIMATE_TOKENS") == "1":
            return -(-len(json.dumps(q, ensure_ascii=False)) // 3)
        key = request_key(q)
        counts_path = self.dir / "counts.json"
        with self._lock:
            if self._counts is None:
                self._counts = json.loads(counts_path.read_text()) if counts_path.exists() else {}
            if key in self._counts:
                return self._counts[key]
        for attempt in range(6):
            status, text = self.http("POST", f"{API}/messages/count_tokens", q, 60)
            if status in (429, 529) and attempt < 5:
                time.sleep(min(60, 2 * 2 ** attempt))  # free endpoint, rate limited: wait and retry
                continue
            break
        if status != 200:
            raise ApiError(status, text)
        n = int(json.loads(text)["input_tokens"])
        with self._lock:
            self._counts[key] = n
            counts_path.write_text(json.dumps(self._counts))
        return n

    def plan(self, bodies: List[Dict[str, Any]], batch: bool = False, expected_output: Optional[int] = None) -> Dict[str, Any]:
        """Price a set of requests before spending: exact input tokens, worst case, expected case. Free."""
        todo = [b for b in bodies if self.cached(b) is None]
        inp = worst = expected = 0.0
        for b in todo:
            n = self.count_tokens(b)
            inp += n
            worst += worst_case(b["model"], n, b["max_tokens"], batch)
            expected += worst_case(b["model"], n, expected_output if expected_output is not None else b["max_tokens"], batch)
        return {
            "requests": len(bodies),
            "already_cached": len(bodies) - len(todo),
            "to_send": len(todo),
            "input_tokens": int(inp),
            "worst_case_usd": round(worst, 4),
            "expected_usd": round(expected, 4),
            "spent_so_far_usd": round(self.spent(), 4),
            "cap_usd": self.cap,
            "fits_cap_worst_case": self.spent() + worst <= self.cap,
        }

    # ── one message ──
    def message(self, body: Dict[str, Any], max_attempts: int = 4) -> Result:
        """One Messages call: from cache if seen before, else under the cap, priced and logged.

        Two identical requests in flight at once (a client retrying a slow call) make one paid call: the second
        waits for the first and reads the cache. A failure before the request can have reached the API (DNS,
        connection refused) is logged as not_sent at $0 and retried; a failure after it was sent is maybe_billed."""
        key = request_key(body)
        while True:
            hit = self.cached(body)
            if hit is not None:
                return Result(hit, 0.0, True)
            with self._lock:
                waiting_on = self._inflight.get(key)
                if waiting_on is None:
                    done = threading.Event()
                    self._inflight[key] = done
            if waiting_on is None:
                break
            waiting_on.wait(timeout=660)  # the other call's transport timeout is 600 s
        try:
            return self._message_uncached(body, max_attempts)
        finally:
            with self._lock:
                self._inflight.pop(key, None)
            done.set()

    def _message_uncached(self, body: Dict[str, Any], max_attempts: int) -> Result:
        worst = worst_case(body["model"], self.count_tokens(body), body["max_tokens"])
        with self._lock:
            if self.spent() + self._reserved + worst > self.cap:
                raise CapReached(f"spent ${self.spent():.4f} + in flight ${self._reserved:.4f} + "
                                 f"this call ${worst:.4f} > cap ${self.cap:.2f}")
            self._reserved += worst
        try:
            for attempt in range(max_attempts):
                try:
                    status, text = self.http("POST", f"{API}/messages", body, 600)
                except Exception as exc:
                    if NOT_SENT.search(str(exc)) and attempt < max_attempts - 1:
                        # the request never reached the API (name lookup, connection refused): not billed, retry
                        self._log(status="not_sent", model=body["model"], cost_usd=0.0, error=str(exc)[:200])
                        time.sleep(min(30, 2 * 2 ** attempt))
                        continue
                    # timeout / connection reset after sending: may be billed, so the worst case is counted
                    self._log(status="maybe_billed", model=body["model"], cost_usd=worst, error=str(exc)[:200])
                    raise
                if status == 200:
                    msg = json.loads(text)
                    cost = price(body["model"], msg.get("usage", {}))
                    self._store(body, msg)  # saved before anything else can fail
                    self._log(status="ok", model=body["model"], key=request_key(body)[:16],
                              usage=msg.get("usage", {}), cost_usd=cost)
                    return Result(msg, cost, False)
                if status in (429, 529) and attempt < max_attempts - 1:
                    time.sleep(min(60, 5 * 2 ** attempt))  # rate limit / overloaded: not billed
                    continue
                if status >= 500:
                    self._log(status="maybe_billed", model=body["model"], cost_usd=worst, error=f"http {status}")
                raise ApiError(status, text)
            raise ApiError(429, "rate limited")
        finally:
            with self._lock:
                self._reserved -= worst

    # ── Batch API (half price) ──
    def batch(self, bodies: List[Dict[str, Any]], name: str, poll_s: float = 30, max_wait_s: float = 26 * 3600) -> Dict[str, Result]:
        """Send the requests not yet cached as one batch (resumable by `name`), wait, and collect.
        Returns {request_key: Result} for every body."""
        state_path = self.dir / f"batch_{name}.json"
        out: Dict[str, Result] = {}
        todo: Dict[str, Dict[str, Any]] = {}
        for b in bodies:
            k = request_key(b)
            hit = self.cached(b)
            if hit is not None:
                out[k] = Result(hit, 0.0, True)
            else:
                todo[k] = b
        if not todo:
            return out
        if state_path.exists():
            state = json.loads(state_path.read_text())
        else:
            worst = sum(worst_case(b["model"], self.count_tokens(b), b["max_tokens"], batch=True) for b in todo.values())
            if self.spent() + worst > self.cap:
                raise CapReached(f"batch worst case ${worst:.4f} + spent ${self.spent():.4f} > cap ${self.cap:.2f}")
            reqs = [{"custom_id": f"r{k[:40]}", "params": b} for k, b in todo.items()]
            status, text = self.http("POST", f"{API}/messages/batches", {"requests": reqs}, 300)
            if status != 200:
                raise ApiError(status, text)
            state = {"id": json.loads(text)["id"], "keys": list(todo), "worst_usd": worst}
            state_path.write_text(json.dumps(state))  # saved before polling: never submitted twice
            # Until results arrive the whole worst case counts against the cap.
            self._log(status="batch_reserved", batch=state["id"], cost_usd=worst)
        deadline = time.time() + max_wait_s
        while True:
            status, text = self.http("GET", f"{API}/messages/batches/{state['id']}", None, 60)
            if status != 200:
                raise ApiError(status, text)
            info = json.loads(text)
            if info.get("processing_status") == "ended":
                break
            if time.time() > deadline:
                raise TimeoutError(f"batch {state['id']} still running; call batch() again to resume")
            time.sleep(poll_s)
        status, text = self.http("GET", info["results_url"], None, 300)
        if status != 200:
            raise ApiError(status, text)
        by_id = {f"r{k[:40]}": k for k in state["keys"]}
        actual = 0.0
        for line in text.splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            k = by_id.get(row["custom_id"])
            if k is None or k not in todo:
                continue
            res = row.get("result", {})
            if res.get("type") == "succeeded":
                msg = res["message"]
                cost = price(todo[k]["model"], msg.get("usage", {}), batch=True)
                actual += cost
                self._store(todo[k], msg)
                out[k] = Result(msg, cost, False)
        # Replace the reservation with what was billed (failed batch requests are not billed).
        self._log(status="batch_settled", batch=state["id"], cost_usd=actual - state["worst_usd"],
                  billed_usd=actual, succeeded=sum(1 for k in todo if k in out))
        state_path.rename(state_path.with_suffix(".done.json"))
        return out


def main(argv: List[str]) -> None:
    if len(argv) >= 2 and argv[0] == "spent":
        g = ClaudeGuard(argv[1], cap_usd=1e9)
        print(f"${g.spent():.4f} spent in {argv[1]}")
    elif argv[:1] == ["check"]:
        status, text = urllib_transport("POST", f"{API}/messages/count_tokens",
                                        {"model": "claude-haiku-5-5", "messages": [{"role": "user", "content": "hi"}]}, 60)
        print("key works (free check)" if status == 200 else f"HTTP {status}: {text[:300]}")
    else:
        print(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
