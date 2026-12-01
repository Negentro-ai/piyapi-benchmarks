"""Two-request Sonnet 5.5 probe after the 17 Nov suspension (owner approved): one LongMemEval question with PiyAPI's own
/ask prompt and one LoCoMo question with mem0's LoCoMo answer prompt. Neither asks the model to write out its thinking
(the likely cause of 100 refusals on mem0's LongMemEval prompt). Exit 0 only if both are answered (not refused).
Standard (non-batch) calls through the vendor_sonnet ledger (cap $8)."""
import os
import sys
from pathlib import Path

os.environ.setdefault("VP_READER", "claude-sonnet-5-5")
os.environ.setdefault("VP_GUARD", "vendor_sonnet")
sys.argv = sys.argv[:1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lme_run  # noqa: E402
import locomo_run  # noqa: E402
from common import guard  # noqa: E402

g = guard("vendor_sonnet", 8.0)
lme = lme_run.load()[7]
loc = locomo_run.read_jsonl(locomo_run.WORK / "contexts.jsonl")[11]
probes = [("lme product", lme_run.answer_body("product", lme)), ("locomo mem0prompt", locomo_run.answer_body("mem0prompt_sonnet", loc))]
ok = True
for name, b in probes:
    b = dict(b)
    b["max_tokens"] = 2500
    try:
        r = g.message(b)
    except Exception as e:  # noqa: BLE001
        print(f"{name}: ERROR {str(e)[:300]}")
        ok = False
        continue
    stop = r.message.get("stop_reason")
    print(f"{name}: stop={stop} cost=${r.cost_usd:.4f} text={r.text[:200]!r}")
    ok = ok and stop != "refusal" and bool(r.text.strip())
print("PROBE", "CLEAN" if ok else "FAILED", f"spent ${g.spent():.4f}")
sys.exit(0 if ok else 1)
