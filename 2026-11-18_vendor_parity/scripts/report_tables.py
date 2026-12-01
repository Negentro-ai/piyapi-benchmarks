"""Markdown tables for the vendor-parity report, from the results/ files (no model calls). Prints to stdout.
Usage: python3 benchmarks/vendor_parity/report_tables.py"""
import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, read_jsonl  # noqa: E402

R = Path(__file__).resolve().parent / "results"


def ci(k, n):
    """95% Wilson interval, in percent."""
    if not n:
        return ""
    p, z = k / n, 1.96
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return f"{100 * (c - h):.1f}-{100 * (c + h):.1f}"


def acc(path, key="correct"):
    j = read_jsonl(path)
    ok = [x for x in j if x.get(key) is not None]
    k = sum(1 for x in ok if x[key])
    return k, len(ok), len(j) - len(ok)


def row(name, path, total, key="correct"):
    k, n, miss = acc(path, key)
    if not n:
        return f"| {name} | not run | | |"
    return f"| {name} | **{k}/{n} = {100 * k / n:.1f}%** | {ci(k, n)} | {miss + (total - n - miss) if total else miss} |"


def main():
    out = []
    out.append("### LoCoMo-10 (1,540 questions, categories 1-4)\n")
    out.append("| Arm (PiyAPI retrieval, Claude Haiku 5.5 reader and judge) | Correct | 95% CI | Not scored |")
    out.append("| --- | --- | --- | --- |")
    for arm, name in (("mem0prompt", "mem0's answer prompt + mem0's judge (their current protocol)"),
                      ("product", "PiyAPI's own /ask prompt + mem0's judge"),
                      ("paper", "mem0 paper harness prompt + J judge (MemoryBench's LoCoMo protocol)")):
        out.append(row(name, R / f"locomo/judged_{arm}.jsonl", 1540))
    cat = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop"}
    out.append("\nBy category (mem0's names):\n")
    out.append("| Arm | " + " | ".join(cat.values()) + " |")
    out.append("| --- |" + " --- |" * len(cat))
    for arm in ("mem0prompt", "product", "paper"):
        j = [x for x in read_jsonl(R / f"locomo/judged_{arm}.jsonl") if x.get("correct") is not None]
        if j:
            cells = []
            for c in cat:
                rows = [x for x in j if x["category"] == c]
                cells.append(f"{sum(x['correct'] for x in rows)}/{len(rows)}")
            out.append(f"| {arm} | " + " | ".join(cells) + " |")

    out.append("\n### LongMemEval-S (500 questions)\n")
    out.append("| Arm | Correct | 95% CI | Not scored |")
    out.append("| --- | --- | --- | --- |")
    out.append(row("mem0's answer prompt + mem0's judge", R / "longmemeval/judged_mem0prompt.jsonl", 500))
    out.append(row("PiyAPI's own prompt + mem0's judge", R / "longmemeval/judged_product.jsonl", 500))
    types = sorted({x["type"] for x in read_jsonl(R / "longmemeval/judged_mem0prompt.jsonl")})
    if types:
        out.append("\n| Arm | " + " | ".join(types) + " |")
        out.append("| --- |" + " --- |" * len(types))
        for arm in ("mem0prompt", "product"):
            j = [x for x in read_jsonl(R / f"longmemeval/judged_{arm}.jsonl") if x.get("correct") is not None]
            if j:
                out.append(f"| {arm} | " + " | ".join(
                    f"{sum(x['correct'] for x in j if x['type'] == t)}/{sum(1 for x in j if x['type'] == t)}" for t in types) + " |")

    for split, total in (("1M", 700), ("10M", 200)):
        out.append(f"\n### BEAM-{split} ({total} questions; pass = mean rubric score >= 0.5)\n")
        out.append("| Arm | Pass | 95% CI | Mean score | Not scored |")
        out.append("| --- | --- | --- | --- | --- |")
        for arm, name in (("mem0prompt", "mem0's answer prompt + mem0's rubric judge"),
                          ("product", "PiyAPI's own prompt + mem0's rubric judge"),
                          ("mem0prompt_sonnet", "mem0's answer prompt + mem0's rubric judge, Sonnet 5.5 reader")):
            j = [x for x in read_jsonl(R / f"beam/{split}_judged_{arm}.jsonl") if x.get("score") is not None]
            if not j:
                out.append(f"| {name} | not run | | | |")
                continue
            k = sum(x["pass"] for x in j)
            out.append(f"| {name} | **{k}/{len(j)} = {100 * k / len(j):.1f}%** | {ci(k, len(j))} | "
                       f"{statistics.mean(x['score'] for x in j):.3f} | {total - len(j)} |")

    out.append("\n### ConvoMem (MemoryBench's six files, seeded sample of 50 per category = 300)\n")
    out.append("| Arm | Correct | 95% CI | Not scored |")
    out.append("| --- | --- | --- | --- |")
    out.append(row("PiyAPI's own prompt + MemoryBench's judges", R / "convomem/judged_product.jsonl", 300))
    out.append(row("MemoryBench's answer prompt + its judges", R / "convomem/judged_memorybench.jsonl", 300))
    out.append(row("MemoryBench's answer prompt + its judges, Sonnet 5.5 reader", R / "convomem/judged_memorybench_sonnet.jsonl", 300))
    cats = ["user_evidence", "assistant_facts_evidence", "changing_evidence", "abstention_evidence",
            "preference_evidence", "implicit_connection_evidence"]
    out.append("\n| Arm | " + " | ".join(c.replace("_evidence", "") for c in cats) + " |")
    out.append("| --- |" + " --- |" * len(cats))
    for arm in ("product", "memorybench"):
        j = [x for x in read_jsonl(R / f"convomem/judged_{arm}.jsonl") if x.get("correct") is not None]
        if j:
            out.append(f"| {arm} | " + " | ".join(
                f"{sum(x['correct'] for x in j if x['category'] == c)}/{sum(1 for x in j if x['category'] == c)}" for c in cats) + " |")

    if (R / "convomem_full/judged_product.jsonl").exists():
        out.append("\n### ConvoMem in full (MemoryBench's six files, all 2,843 questions; Claude Haiku 5.5 reader and judge)\n")
        out.append("| Arm | Correct | 95% CI | Not scored |")
        out.append("| --- | --- | --- | --- |")
        out.append(row("PiyAPI's own prompt + MemoryBench's judges", R / "convomem_full/judged_product.jsonl", 2843))
        mb_judged, mb_answers = R / "convomem_full/judged_memorybench.jsonl", R / "convomem_full/answers_memorybench.jsonl"
        if mb_judged.exists() or not mb_answers.exists():
            out.append(row("MemoryBench's answer prompt + its judges", mb_judged, 2843))
        else:
            out.append(f"| MemoryBench's answer prompt + its judges | answered ({len(read_jsonl(mb_answers))} of 2,843); "
                       "judging owed | | |")
        out.append("\n| Arm | " + " | ".join(c.replace("_evidence", "") for c in cats) + " |")
        out.append("| --- |" + " --- |" * len(cats))
        for arm in ("product", "memorybench"):
            j = [x for x in read_jsonl(R / f"convomem_full/judged_{arm}.jsonl") if x.get("correct") is not None]
            if j:
                out.append(f"| {arm} | " + " | ".join(
                    f"{sum(x['correct'] for x in j if x['category'] == c)}/{sum(1 for x in j if x['category'] == c)}"
                    for c in cats) + " |")

    out.append("\n### xAFS (94 questions of dp_001-011; Claude Haiku 5.5 reader and judge, answer.py's judge prompt)\n")
    out.append("| Arm | Correct | 95% CI | Not scored |")
    out.append("| --- | --- | --- | --- |")
    for arm, name in (("round19", "PiyAPI context, today's code (round 19)"),
                      ("round2", "PiyAPI context, round 2 (the arm graded 80% on Gemini)"),
                      ("oracle", "gold files only (ceiling)"),
                      ("round19_sonnet", "PiyAPI context, round 19, Sonnet 5.5 reader"),
                      ("oracle_sonnet", "gold files only, Sonnet 5.5 reader")):
        out.append(row(name, R / f"xafs/judged_{arm}.jsonl", 94))

    # Sonnet reader trial: the same questions, the same Haiku judge, only the reader changed.
    out.append("\n### Sonnet 5.5 reader against Haiku 5.5 (vendor protocol, same Haiku judge, same questions)\n")
    out.append("| Benchmark | Questions | Haiku reader | Sonnet reader | Sonnet wins / losses | mem0 (gpt-5) |")
    out.append("| --- | --- | --- | --- | --- | --- |")
    for bench, path, arm, vendor in (("LongMemEval-S, mem0 prompt", "longmemeval", "mem0prompt", "94.4% README, 93.4% file"),
                                     ("LongMemEval-S, PiyAPI prompt", "longmemeval", "product", "94.4% README, 93.4% file"),
                                     ("LoCoMo, mem0 prompt", "locomo", "mem0prompt", "92.5% README, 91.6% file")):
        son = {x["qid"]: x["correct"] for x in read_jsonl(R / f"{path}/judged_{arm}_sonnet.jsonl") if x.get("correct") is not None}
        hai = {x["qid"]: x["correct"] for x in read_jsonl(R / f"{path}/judged_{arm}.jsonl") if x.get("correct") is not None}
        ks = [k for k in son if k in hai]
        if not ks:
            out.append(f"| {bench} | not run | | | | {vendor} |")
            continue
        h, so = sum(hai[k] for k in ks), sum(son[k] for k in ks)
        w, l = sum(1 for k in ks if son[k] and not hai[k]), sum(1 for k in ks if hai[k] and not son[k])
        out.append(f"| {bench} | {len(ks)} | {h}/{len(ks)} = {100 * h / len(ks):.1f}% | **{so}/{len(ks)} = {100 * so / len(ks):.1f}%** "
                   f"({ci(so, len(ks))}) | {w} / {l} | {vendor} |")

    # spend
    out.append("\n### Spend (Claude, Batch API, from the guard ledgers)\n")
    out.append("| Experiment | Billed |")
    out.append("| --- | --- |")
    tot = 0.0
    for d in sorted((ROOT / "benchmarks/results/claude_runs").glob("vendor_*")):
        led = d / "ledger.jsonl"
        if led.exists():
            b = sum(json.loads(l).get("billed_usd", 0) for l in led.read_text().splitlines()
                    if l.strip() and "settled" in l) + sum(json.loads(l)["cost_usd"] for l in led.read_text().splitlines()
                                                         if l.strip() and json.loads(l).get("status") == "ok")
            tot += b
            out.append(f"| {d.name} | ${b:.2f} |")
    out.append(f"| **total** | **${tot:.2f}** |")
    print("\n".join(out))


if __name__ == "__main__":
    main()
