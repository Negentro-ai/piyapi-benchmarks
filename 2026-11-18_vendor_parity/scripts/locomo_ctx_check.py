"""LoCoMo context comparison without a model: size, every evidence turn shown, and turns printed twice in one block.
Usage: locomo_ctx_check.py <a.jsonl> <b.jsonl>"""
import json, re, statistics, sys
data = json.load(open("benchmarks/data/locomo10.json"))
turn = {}
for ci, s in enumerate(data):
    for k, v in s["conversation"].items():
        if isinstance(v, list):
            for t in v:
                turn[(ci, t["dia_id"])] = t.get("text", "")
norm = lambda x: re.sub(r"\s+", " ", x.lower()).strip()
# Resolved-date notes the packer adds after relative phrases ("last year [≈2022]") are removed before matching.
DATE_NOTE = re.compile(r" \[(?:≈|\d{4})[^\]\n]*\]")
def stats(path):
    rows = {json.loads(l)["qid"]: json.loads(l) for l in open(path)}
    toks, ev_all, dup = [], 0, 0
    for r in rows.values():
        u = r["user"] or ""
        toks.append(len(u) // 4)
        ctx = norm(DATE_NOTE.sub("", u))
        evs = [turn.get((r["conv"], e), "") for e in r.get("evidence", [])]
        evs = [norm(e)[:80] for e in evs if len(e) > 10]
        ev_all += all(e in ctx for e in evs) if evs else 1
        for block in re.findall(r"<memory[^>]*>\n(.*?)\n</memory>", u, re.S):
            lines = [norm(l) for l in block.split("\n") if len(l) >= 20]
            dup += len(lines) - len(set(lines))
    return rows, toks, ev_all, dup
for p in sys.argv[1:]:
    rows, toks, ev, dup = stats(p)
    print(f"{p.split('/')[-1]:32} n {len(rows)}  tokens med {statistics.median(toks):.0f} mean {statistics.mean(toks):.0f}  all-evidence {ev}/{len(rows)}  repeated lines {dup}")
