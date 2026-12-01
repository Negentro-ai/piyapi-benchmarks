"""A/B of the judgement rule (LEAN_JUDGEMENT_RULE) before it goes into the product: the questions it would touch
(JUDGEMENT_QUESTION, mirrored from leanLegs.ts) get PiyAPI's own prompt with rule (7) appended; everything else in
the prompt is the saved context the product arm was graded on. Same Haiku reader and judges as that arm.
  python3 benchmarks/vendor_parity/judgement_ab.py      (LoCoMo open-domain matches + LongMemEval matches)"""
import json
import re
import sys
from pathlib import Path

sys.argv = sys.argv[:1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import locomo_run as L  # noqa: E402
import lme_run as E  # noqa: E402
from common import READER, body, guard, judge_body, read_jsonl, run_batch, write_jsonl  # noqa: E402

# Mirrors src/services/retrieval/leanLegs.ts JUDGEMENT_QUESTION and leanPrompts.ts LEAN_JUDGEMENT_RULE.
JUDGEMENT_QUESTION = re.compile(
    r"\blikely\b|^\s*(?:would|might)\s+(?!you\b)\S+|^\s*(?:what|which|who|where|how)\b[^?]{0,80}\b(?:would|might)\b(?!\s+you\b)"
    r"|\bdo you think\b|^\s*based on\b", re.I)
RULE = (' (7) This question asks what someone would likely do, think, want or be. Give the most likely answer the '
        'excerpts support, stated first (for example "Likely no" or "Probably yes"), then the excerpts it rests on and '
        'why; say that you do not know only if the excerpts give no basis at all.')

out = {}
# LoCoMo
ctx = [r for r in read_jsonl(L.WORK / "contexts.jsonl") if JUDGEMENT_QUESTION.search(r["question"])]
g = guard("vendor_locomo", 9)
texts = run_batch(g, [body(READER, r["user"], system=(r["system"] or "") + RULE, max_tokens=1500) for r in ctx], "locomo_judgement_ab")
judged = run_batch(g, [judge_body("claude-haiku-5-5", L.M.get_judge_prompt(r["category"], r["question"], L.M.preprocess_answer(r["category"], r["answer"]), (t or "").strip()),
                                  system=L.M.JUDGE_SYSTEM_PROMPT) for r, t in zip(ctx, texts)], "locomo_judgement_ab_judge")
from common import parse_label  # noqa: E402
base = {x["qid"]: x["correct"] for x in read_jsonl(L.RES / "judged_product.jsonl")}
rows = [{"qid": r["qid"], "question": r["question"], "gold": r["answer"], "answer": t, "correct": parse_label(j),
         "baseline": base.get(r["qid"])} for r, t, j in zip(ctx, texts, judged)]
write_jsonl(L.RES / "judgement_ab.jsonl", rows)
ok = [x for x in rows if x["correct"] is not None]
out["locomo"] = {"n": len(rows), "with_rule": sum(x["correct"] for x in ok), "without": sum(1 for x in rows if x["baseline"]),
                 "wins": sum(1 for x in ok if x["correct"] and not x["baseline"]), "losses": sum(1 for x in ok if not x["correct"] and x["baseline"])}
# LongMemEval
lrows = [r for r in E.load() if JUDGEMENT_QUESTION.search(r["question"])]
g2 = guard("vendor_lme", 4)
lt = run_batch(g2, [body(READER, r["user"], system=(r["system"] or "") + RULE, max_tokens=2000) for r in lrows], "lme_judgement_ab")
lj = run_batch(g2, [judge_body("claude-haiku-5-5", E.M.get_judge_prompt(r["type"], r["qid"], r["question"], r["answer"], (t or "").strip(), r["qdate"]))
                    for r, t in zip(lrows, lt)], "lme_judgement_ab_judge")
lbase = {x["qid"]: x["correct"] for x in read_jsonl(E.RES / "judged_product.jsonl")}
lr = [{"qid": r["qid"], "question": r["question"], "correct": E.yes_no(j), "baseline": lbase.get(r["qid"]), "answer": t} for r, t, j in zip(lrows, lt, lj)]
write_jsonl(E.RES / "judgement_ab.jsonl", lr)
out["longmemeval"] = {"n": len(lr), "with_rule": sum(1 for x in lr if x["correct"]), "without": sum(1 for x in lr if x["baseline"])}
print(json.dumps(out, indent=1))
print(f"spent: locomo ledger ${g.spent():.4f}, lme ledger ${g2.spent():.4f}")
