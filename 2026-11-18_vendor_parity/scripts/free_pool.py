"""Calls to the free OpenAI pool (keys OPENAI_FREE_KEY_1/_2 in ~/.config/piyapi/openai_free_pool_keys.env, never
printed) with a hard daily token cap shared by every run of this harness.

OpenAI may bill tokens past the free allowance instead of refusing them, so before each call the tokens used today
(UTC day) by ALL of this harness's free-pool runs are summed from their cost files (results/**/*.cost.json) and the
call is refused once DAILY_TOKENS would be passed. Each run's usage is also mirrored to
benchmarks/longmemeval/live_cost_eval/out/vendor_<name>.cost.json, where the other free-pool jobs look.
"""
import glob
import json
import threading
import time
from pathlib import Path
from urllib import error, request

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def today() -> str:
    return time.strftime("%Y-%m-%d", time.gmtime())


def _keys():
    env = Path.home() / ".config/piyapi/openai_free_pool_keys.env"
    vals = {}
    for line in env.read_text().splitlines():
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.split("=", 1)
            vals[k.strip().removeprefix("export ").strip()] = v.strip().strip('"').strip("'")
    return [vals[k] for k in ("OPENAI_FREE_KEY_1", "OPENAI_FREE_KEY_2") if vals.get(k)]


def used_today(exclude: Path | None = None) -> int:
    """Tokens this harness's free-pool runs used today, from their cost files (the caller's own file excluded)."""
    total = 0
    for p in glob.glob(str(HERE / "results/**/*.cost.json"), recursive=True):
        if exclude is not None and Path(p).resolve() == exclude.resolve():
            continue
        try:
            total += json.loads(Path(p).read_text()).get("by_day", {}).get(today(), 0)
        except (OSError, ValueError):
            pass
    return total


class FreePool:
    def __init__(self, cost_path: Path, name: str, daily: int, model: str = "gpt-5-mini", effort: str = "low"):
        self.cost_path, self.daily, self.model, self.effort = cost_path, daily, model, effort
        self.mirror = ROOT / f"benchmarks/longmemeval/live_cost_eval/out/vendor_{name}.cost.json"
        self.cost = json.loads(cost_path.read_text()) if cost_path.exists() else {
            "in": 0, "out": 0, "calls": 0, "by_day": {}, "model": model}
        self.keys = _keys()
        self.lock = threading.Lock()
        self.turn = 0

    def today_total(self) -> int:
        return used_today(exclude=self.cost_path) + self.cost["by_day"].get(today(), 0)

    def chat(self, prompt: str, system: str | None = None, max_out: int = 6000) -> str:
        with self.lock:
            if self.today_total() >= self.daily:
                raise SystemExit(f"daily token cap reached ({self.daily:,} for all free-pool runs); resume after 00:00 UTC")
            key = self.keys[self.turn % len(self.keys)]
            self.turn += 1
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        data = json.dumps({"model": self.model, "messages": msgs, "max_completion_tokens": max_out,
                           "reasoning_effort": self.effort}).encode()
        for attempt in range(6):
            req = request.Request("https://api.openai.com/v1/chat/completions", data=data,
                                  headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
            try:
                with request.urlopen(req, timeout=300) as r:
                    b = json.loads(r.read())
                u = b.get("usage") or {}
                with self.lock:
                    d, n = today(), u.get("prompt_tokens", 0) + u.get("completion_tokens", 0)
                    self.cost["in"] += u.get("prompt_tokens", 0)
                    self.cost["out"] += u.get("completion_tokens", 0)
                    self.cost["calls"] += 1
                    self.cost["by_day"][d] = self.cost["by_day"].get(d, 0) + n
                    text = json.dumps(self.cost)
                    self.cost_path.write_text(text)
                    self.mirror.write_text(text)
                return (b["choices"][0]["message"].get("content") or "").strip()
            except error.HTTPError as e:
                if e.code in (429, 500, 502, 503):
                    time.sleep(10 * (attempt + 1))
                    continue
                raise RuntimeError(f"OpenAI {e.code}: {e.read()[:200]!r}")
            except (error.URLError, TimeoutError):
                time.sleep(10 * (attempt + 1))
        raise RuntimeError("OpenAI: retries exhausted")
