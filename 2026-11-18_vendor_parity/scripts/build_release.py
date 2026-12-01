"""Build the publishable release folder benchmarks/release/2026-11-18_vendor_parity/ from results/ and work/.

Contents: per-question files for every benchmark and arm (question, gold, PiyAPI's answer, verdict, the judge's own
text), the PiyAPI contexts each reader saw (gzip, deterministic), the harness scripts, the vendors' code versions,
RESULTS.md (generated from the per-question files), SHA256SUMS and verify.py (recomputes RESULTS from the files).
No model calls. Usage: python3 benchmarks/vendor_parity/build_release.py
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import shutil
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RES, WORK = HERE / "results", HERE / "work"
REL = ROOT / "benchmarks/release/2026-11-18_vendor_parity"

# (benchmark, arm, reader, protocol label)
ARMS = [
    ("locomo", "mem0prompt", "claude-haiku-5-5", "mem0 answer prompt + mem0 judge"),
    ("locomo", "product", "claude-haiku-5-5", "PiyAPI prompt + mem0 judge"),
    ("locomo", "paper", "claude-haiku-5-5", "mem0 paper harness (MemoryBench LoCoMo) prompt + J judge"),
    ("locomo", "mem0prompt_sonnet", "claude-sonnet-5-5", "mem0 answer prompt + mem0 judge"),
    ("locomo", "product_named_off", "claude-haiku-5-5", "PiyAPI prompt + mem0 judge; LEAN_NAMED_SPEAKER_UNITS=off"),
    ("locomo", "product_named_on", "claude-haiku-5-5", "PiyAPI prompt + mem0 judge; LEAN_NAMED_SPEAKER_UNITS on"),
    ("longmemeval", "mem0prompt", "claude-haiku-5-5", "mem0 answer prompt + mem0 judge"),
    ("longmemeval", "product", "claude-haiku-5-5", "PiyAPI prompt + mem0 judge"),
    ("longmemeval", "product_sonnet", "claude-sonnet-5-5", "PiyAPI prompt + mem0 judge"),
    ("beam_1M", "mem0prompt", "claude-haiku-5-5", "mem0 answer prompt + mem0 rubric judge"),
    ("beam_1M", "product", "claude-haiku-5-5", "PiyAPI prompt + mem0 rubric judge"),
    ("beam_1M", "mem0prompt_sonnet", "claude-sonnet-5-5", "mem0 answer prompt + mem0 rubric judge"),
    ("beam_10M", "mem0prompt", "claude-haiku-5-5", "mem0 answer prompt + mem0 rubric judge"),
    ("beam_10M", "product", "claude-haiku-5-5", "PiyAPI prompt + mem0 rubric judge"),
    ("beam_10M", "mem0prompt_sonnet", "claude-sonnet-5-5", "mem0 answer prompt + mem0 rubric judge"),
    ("convomem", "product", "claude-haiku-5-5", "PiyAPI prompt + MemoryBench judges (300 sample)"),
    ("convomem", "memorybench", "claude-haiku-5-5", "MemoryBench answer prompt + judges (300 sample)"),
    ("convomem", "memorybench_sonnet", "claude-sonnet-5-5", "MemoryBench answer prompt + judges (300 sample)"),
    ("convomem_full", "product", "claude-haiku-5-5", "PiyAPI prompt + MemoryBench judges (all 2,843)"),
    ("convomem_full", "memorybench", "claude-haiku-5-5", "MemoryBench answer prompt + judges (all 2,843)"),
    ("xafs", "round19", "claude-haiku-5-5", "PiyAPI prompt (round 19 code) + xAFS judge"),
    ("xafs", "round2", "claude-haiku-5-5", "PiyAPI prompt (round 2 code) + xAFS judge"),
    ("xafs", "oracle", "claude-haiku-5-5", "gold files only + xAFS judge"),
    ("xafs", "round19_sonnet", "claude-sonnet-5-5", "PiyAPI prompt (round 19 code) + xAFS judge"),
    ("xafs", "oracle_sonnet", "claude-sonnet-5-5", "gold files only + xAFS judge"),
]
JUDGE = "claude-haiku-5-5"


def jl(p: Path):
    return [json.loads(l) for l in p.read_text().split("\n") if l.strip()] if p.exists() else []


def files(bench: str, arm: str):
    if bench.startswith("beam_"):
        s = bench.split("_")[1]
        return RES / f"beam/{s}_answers_{arm}.jsonl", RES / f"beam/{s}_judged_{arm}.jsonl", "questionId"
    if bench == "xafs":
        return RES / f"xafs/answers_{arm}.jsonl", RES / f"xafs/judged_{arm}.jsonl", None
    return RES / f"{bench}/answers_{arm}.jsonl", RES / f"{bench}/judged_{arm}.jsonl", "qid"


def xafs_questions():
    out = {}
    root = ROOT / "benchmarks/xafs/data"
    for dp in sorted(os.listdir(root)):
        f = root / dp / "question.json"
        if dp.startswith("dp_") and f.exists():
            for q in json.load(open(f)):
                out[(dp, q["id"])] = q
    return out


def merged(bench: str, arm: str):
    ap, jp, key = files(bench, arm)
    ans, jud = jl(ap), jl(jp)
    if not ans or not jud:
        return []
    if bench == "xafs":
        qs = xafs_questions()
        a = {(x["dp"], x["id"]): x for x in ans}
        rows = []
        for j in jud:
            k = (j["dp"], j["id"])
            q = qs[k]
            rows.append({"id": f"{k[0]}/{k[1]}", "family": q["family"], "question": q["prompt"], "gold": q["gold_answer"],
                         "answer": a.get(k, {}).get("answer"), "correct": j.get("correct"), "judge_text": j.get("judge_raw")})
        return rows
    a = {x[key]: x for x in ans}
    rows = []
    for j in jud:
        x = a.get(j[key], {})
        r = {"id": j[key]}
        for f in ("category", "type", "question", "gold", "qdate", "rubric"):
            if x.get(f) is not None:
                r[f] = x[f]
        if r.get("category") is None and j.get("category") is not None:
            r["category"] = j["category"]
        r["answer"] = x.get("answer_text")
        if bench.startswith("beam_"):
            r["score"], r["pass"] = j.get("score"), j.get("pass")
            r["rubric_scores"] = [{"item": n["nugget"], "score": n["score"], "judge_text": n.get("raw")} for n in j.get("nuggets", [])]
        else:
            r["correct"] = j.get("correct")
            r["judge_text"] = j.get("judge_raw")
            if j.get("rejudged"):
                r["rejudged"] = j["rejudged"]
                r["first_correct"], r["first_judge_text"] = j.get("first_correct"), j.get("first_judge_raw")
        if x.get("repaired"):
            r["re_asked_after_token_limit"] = True
        rows.append(r)
    return rows


def ci(k, n):
    if not n:
        return ""
    p, z = k / n, 1.96
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return f"{100 * (c - h):.1f}-{100 * (c + h):.1f}"


def score_line(bench, rows):
    if bench.startswith("beam_"):
        ok = [r for r in rows if r.get("score") is not None]
        k = sum(1 for r in ok if r["pass"])
        return k, len(ok), f"pass {k}/{len(ok)} = {100 * k / len(ok):.1f}% ({ci(k, len(ok))}), mean score {statistics.mean(r['score'] for r in ok):.3f}"
    ok = [r for r in rows if r.get("correct") is not None]
    k = sum(1 for r in ok if r["correct"])
    return k, len(ok), f"{k}/{len(ok)} = {100 * k / len(ok):.1f}% ({ci(k, len(ok))})"


def write_gz(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(dst, "wb", mtime=0) as f:
        f.write(src.read_bytes())


def main():
    if REL.exists():
        shutil.rmtree(REL)
    (REL / "per_question").mkdir(parents=True)
    results, pending = [], []
    for bench, arm, reader, proto in ARMS:
        rows = merged(bench, arm)
        if not rows:
            ap, jp, _ = files(bench, arm)
            if ap.exists() and not jp.exists():
                pending.append(f"- {bench} / {arm} ({reader}, {proto}): answered, not judged yet.")
            continue
        p = REL / "per_question" / bench / f"{arm}.jsonl.gz"
        p.parent.mkdir(parents=True, exist_ok=True)
        with gzip.GzipFile(p, "wb", mtime=0) as f:
            f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode())
        k, n, line = score_line(bench, rows)
        results.append((bench, arm, reader, proto, line))
    # Contexts the readers saw (what PiyAPI retrieved and packed).
    ctx = {
        "locomo/contexts_product_arm.jsonl.gz": WORK / "locomo/contexts.jsonl",
        "locomo/contexts_named_speaker_off.jsonl.gz": WORK / "locomo/ctx_named_off.jsonl",
        "locomo/contexts_named_speaker_on.jsonl.gz": WORK / "locomo/ctx_named_on2.jsonl",
        "beam_1M/prompts.jsonl.gz": WORK / "beam/1M_prompts.jsonl",
        "beam_10M/prompts.jsonl.gz": WORK / "beam/10M_prompts.jsonl",
        "convomem/contexts.jsonl.gz": WORK / "convomem/contexts.jsonl",
        "convomem_full/contexts.jsonl.gz": WORK / "convomem_full/contexts.jsonl",
        "xafs/prompts_round19.jsonl.gz": ROOT / "benchmarks/xafs/work/ctx_r19c.jsonl",
        "xafs/prompts_round2.jsonl.gz": ROOT / "benchmarks/xafs/work/ctx_on.jsonl",
    }
    for dst, src in ctx.items():
        if not src.exists():
            continue
        if dst.startswith("beam_"):
            # The reader's exact prompt, and each candidate's id, rank and date: the harness dump also carries every
            # candidate turn's full text (the reader never saw it whole), which made these files 60 MB.
            slim = []
            for r in jl(src):
                rec = r.get("recall") or {}
                slim.append({k: r[k] for k in ("questionId", "conversationId", "category", "question", "asOf") if k in r} |
                            {"prompt": r.get("prompt"),
                             "recall": {"usedEvidenceTokens": rec.get("usedEvidenceTokens"),
                                        "results": [{k: x.get(k) for k in ("rank", "memoryId", "occurredAt")}
                                                    for x in rec.get("results", [])]}})
            tmp = WORK / f".slim_{dst.replace('/', '_')}"
            tmp.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in slim))
            write_gz(tmp, REL / "contexts" / dst)
            tmp.unlink()
        else:
            write_gz(src, REL / "contexts" / dst)
    # The harness, as run.
    for f in ["common.py", "locomo_run.py", "lme_run.py", "beam_run.py", "convomem_run.py", "xafs_run.py",
              "judgement_ab.py", "locomo_ctx_check.py", "report_tables.py", "build_release.py", "sonnet_probe.py",
              "run_sonnet_parallel.sh", "run_paid_stages.sh", "finalize.sh", "drop_repaired.py", "retry.sh",
              "lme_temporal_coverage.py", "locomo_depth_sweep.py", "locomo_depth_ab_free.py", "lme_depth_sweep.py",
              "lme_depth_ab_free.py", "free_pool.py", "judge_consistency.py", "test_checks.py"]:
        if (HERE / f).exists():
            (REL / "scripts").mkdir(exist_ok=True)
            shutil.copy2(HERE / f, REL / "scripts" / f)
    shutil.copy2(ROOT / "benchmarks/harness/claude_guard.py", REL / "scripts" / "claude_guard.py")
    # RESULTS.md
    lines = ["# Results (generated from per_question/ by build_release.py; verify.py recomputes them)", "",
             f"Judge for every arm: {JUDGE} (the vendors used gpt-5 for mem0's protocols). 95% Wilson intervals.", "",
             "| Benchmark | Arm | Reader | Protocol | Result |", "| --- | --- | --- | --- | --- |"]
    lines += [f"| {b} | {a} | {r} | {p} | {l} |" for b, a, r, p, l in results]
    if pending:
        lines += ["", "Not in this release yet:", ""] + pending
    (REL / "RESULTS.md").write_text("\n".join(lines) + "\n")
    shutil.copy2(HERE / "release_README.md", REL / "README.md")
    shutil.copy2(HERE / "release_verify.py", REL / "verify.py")
    # SHA256SUMS over everything but itself
    sums = []
    for p in sorted(REL.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS":
            sums.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(REL)}")
    (REL / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    total = sum(p.stat().st_size for p in REL.rglob("*") if p.is_file())
    print(f"release: {REL.relative_to(ROOT)}  {len(sums)} files, {total / 1e6:.1f} MB, {len(results)} arms")
    print("\n".join(f"  {b:14} {a:20} {l}" for b, a, _, _, l in results))


if __name__ == "__main__":
    main()
