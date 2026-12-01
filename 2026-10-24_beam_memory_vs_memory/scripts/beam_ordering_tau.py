"""Score BEAM event-ordering answers the way past.dev's published run does: Kendall rank correlation between the
order of the given topics (`ordering_tested`) and the order in which the answer lists them, clipped at 0.

Usage: python3 -I benchmarks/harness/beam_ordering_tau.py benchmarks/results/lean_recall_<label>.json
A topic is located in the answer as the first line sharing at least half of the topic's content words; a topic not
found is left out of the correlation (the "topics matched" column says how many were found). No model, no cost.
"""
import itertools, json, re, sys

def norm(s):
    return re.sub(r"[^a-z0-9 ]", " ", s.lower()).split()

def tau_for(answer, topics):
    lines = [l for l in answer.split("\n") if l.strip()]
    pos = []
    for t in topics:
        tw = set(w for w in norm(re.sub(r"^\d+(st|nd|rd|th):\s*", "", t)) if len(w) > 3)
        best, bs = None, 0.0
        for i, l in enumerate(lines):
            ov = len(tw & set(norm(l))) / max(1, len(tw))
            if ov > bs:
                bs, best = ov, i
        pos.append(best if bs >= 0.5 else None)
    found = [(i, p) for i, p in enumerate(pos) if p is not None]
    if len(found) < 2:
        return 0.0, len(found)
    conc = disc = 0
    for (i1, p1), (i2, p2) in itertools.combinations(found, 2):
        if (p1 - p2) * (i1 - i2) > 0:
            conc += 1
        elif (p1 - p2) * (i1 - i2) < 0:
            disc += 1
    n = len(found)
    return max(0.0, (conc - disc) / (n * (n - 1) / 2)), len(found)

def main():
    rows = json.load(open(sys.argv[1]))["rows"]
    base = sys.argv[2] if len(sys.argv) > 2 else "benchmarks/data/beam/10M"
    qs = {}
    for ch in range(1, 11):
        try:
            d = json.load(open(f"{base}/{ch}/probing_questions.json"))
        except FileNotFoundError:
            continue
        for i, q in enumerate(d.get("event_ordering", [])):
            qs[(ch, i)] = q
    taus, cov = [], []
    for r in rows:
        if r.get("cat") != "event_ordering" or (r["chatId"], r["qIdx"]) not in qs:
            continue
        topics = qs[(r["chatId"], r["qIdx"])].get("ordering_tested") or []
        t, n = tau_for(r.get("answer") or "", topics)
        taus.append(t)
        cov.append(n / max(1, len(topics)))
        print(f"chat{r['chatId']} q{r['qIdx']}: tau {t:.2f}, topics found {n}/{len(topics)}")
    if taus:
        print(f"event ordering by rank correlation: {100 * sum(taus) / len(taus):.1f}  (topics matched {100 * sum(cov) / len(cov):.0f}%, n={len(taus)})")

if __name__ == "__main__":
    main()
