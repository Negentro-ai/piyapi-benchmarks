"""Tables for the memory-against-memory comparison (vendor report sections 14/16/23, publication draft section 5).

Reads stored per-question files from benchmarks/results and prints, per ability: pass counts, mean rubric, mean
context tokens, and the overlap of passes between two runs. A rejudge_rubric_*.json file may stand in for a run's
grades (its rows carry the new judge's score/isPassed); then the context tokens come from the run it re-graded.

Usage:
  python3 -I benchmarks/harness/beam_mvm_summary.py A=<file> B=<file> [--name-a=PiyAPI --name-b=past.dev]
  python3 -I benchmarks/harness/beam_mvm_summary.py A=<file> --agree=<rejudge file>    # judge agreement on one run
A file is a path or a bare label (lean_recall_<label>.json / rejudge_rubric_<label>__<judge>.json under benchmarks/results).
Standard library only.
"""
import json
import os
import sys

CATS = [
    "multi_session_reasoning", "temporal_reasoning", "event_ordering", "summarization", "instruction_following",
    "knowledge_update", "information_extraction", "preference_following", "contradiction_resolution", "abstention",
]
RESULTS = os.path.join(os.getcwd(), "benchmarks", "results")


def load(spec):
    p = spec
    if not os.path.exists(p):
        for cand in (f"lean_recall_{spec}.json", f"rejudge_rubric_{spec}.json"):
            if os.path.exists(os.path.join(RESULTS, cand)):
                p = os.path.join(RESULTS, cand)
                break
    d = json.load(open(p))
    rows = {}
    for r in d["rows"]:
        if r.get("notScored") or r.get("score") is None:
            continue
        rows[(str(r["chatId"]), r["cat"], int(r["qIdx"]))] = r
    return os.path.basename(p), rows


def table(name_a, A, name_b=None, B=None):
    keys = [k for k in A if B is None or k in B]
    print(f"{'ability':26s} | {name_a:>22s} | " + (f"{name_b:>22s} | both  only A  only B" if B is not None else ""))
    totals = []
    for c in CATS + ["ALL"]:
        ks = [k for k in keys if c == "ALL" or k[1] == c]
        if not ks:
            continue
        a = [A[k] for k in ks]
        pa = sum(1 for r in a if r.get("isPassed"))
        ra = 100 * sum(float(r["score"]) for r in a) / len(a)
        ta = sum(int(r.get("tokens") or 0) for r in a) / len(a)
        line = f"{c:26s} | {pa:3d}/{len(ks):<3d} {ra:5.1f} {ta:7.0f} | "
        if B is not None:
            b = [B[k] for k in ks]
            pb = sum(1 for r in b if r.get("isPassed"))
            rb = 100 * sum(float(r["score"]) for r in b) / len(b)
            tb = sum(int(r.get("tokens") or 0) for r in b) / len(b)
            both = sum(1 for k in ks if A[k].get("isPassed") and B[k].get("isPassed"))
            oa = sum(1 for k in ks if A[k].get("isPassed") and not B[k].get("isPassed"))
            ob = sum(1 for k in ks if B[k].get("isPassed") and not A[k].get("isPassed"))
            line += f"{pb:3d}/{len(ks):<3d} {rb:5.1f} {tb:7.0f} | {both:4d} {oa:6d} {ob:6d}"
        print(line)


def agreement(name, A, R):
    keys = [k for k in A if k in R]
    same_pass = sum(1 for k in keys if bool(A[k].get("isPassed")) == bool(R[k].get("isPassed")))
    diff = [abs(float(A[k]["score"]) - float(R[k]["score"])) for k in keys]
    pa = sum(1 for k in keys if A[k].get("isPassed")); pr = sum(1 for k in keys if R[k].get("isPassed"))
    ra = 100 * sum(float(A[k]["score"]) for k in keys) / len(keys); rr = 100 * sum(float(R[k]["score"]) for k in keys) / len(keys)
    print(f"{name}: n={len(keys)} stored judge pass {pa} rubric {ra:.1f} | second judge pass {pr} rubric {rr:.1f} | "
          f"same pass verdict {same_pass}/{len(keys)} ({100*same_pass/len(keys):.0f}%), mean |score diff| {sum(diff)/len(diff):.3f}")


def main(argv):
    args = {a.split("=", 1)[0].lstrip("-"): a.split("=", 1)[1] for a in argv if "=" in a}
    name_a = args.get("name-a", "A"); name_b = args.get("name-b", "B")
    fa, A = load(args["A"])
    if "agree" in args:
        fr, R = load(args["agree"])
        print(f"A = {fa}\nsecond judge = {fr}")
        agreement(name_a, A, R)
        table(name_a + " (stored)", A, name_a + " (2nd judge)", R)
        return
    if "B" in args:
        fb, B = load(args["B"])
        print(f"A = {fa}\nB = {fb}")
        table(name_a, A, name_b, B)
    else:
        print(f"A = {fa}")
        table(name_a, A)


if __name__ == "__main__":
    main(sys.argv[1:])
