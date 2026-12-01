"""Find judge verdicts that contradict themselves (no model calls): the label is "no" while the judge's own closing
summary (the text after </judge_thinking>, before the final word) says the response matches the correct answer, or
the label is "yes" while the summary says the response is wrong.
Double negatives that mean "fine" ("does not contradict", "not shown to be wrong") are removed before the negative
check. Prints counts per arm and writes the ids to work/judge_contradictions.json; read the listed rows before quoting.

  python3 benchmarks/vendor_parity/judge_consistency.py
"""
import glob
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
POS = re.compile(r"\bmatch(?:es|ing)?\b|\bis correct\b|\bcorrectly (?:states|gives|identifies|names)|\bequivalent\b"
                 r"|\bcaptures\b|\bexactly the correct\b|\b(?:stated|given|answered) correctly\b|\bsame (?:\w+\s+){0,3}as the correct\b|\bsame core (?:fact|answer|value)\b", re.I)
FINE = re.compile(r"\b(?:does not|doesn't|do not|don't|did not|didn't|not|without|no)\s+(?:\w+\s+){0,2}"
                  r"(?:contradict|conflict|change|undermine)\w*|(?:\bnot|n't) (?:\w+\s+){0,4}(?:wrong|incorrect)\b", re.I)
NEG = re.compile(r"\b(?:not|n't|never)\b[^.]{0,40}\b(?:match|correct|equivalent|capture)|\bincorrect\b|\bmismatch"
                 r"|\bwrong\b|\bfails?\b|\bmissing\b|\bomits?\b|\bcontradict|\bdeclines?\b|\bhedg", re.I)


# For the reverse error (label yes, summary says wrong) only plain negative verdict words count; "hedging" or
# "declines" in a summary that still accepts the answer are not a contradiction.
NEG_STRICT = re.compile(r"\bincorrect\b|\b(?:does not|doesn't|do not|don't|not) match|\bwrong\b|\bfails? to\b", re.I)


def contradicts(raw: str, correct) -> bool:
    """True when the verdict's label contradicts the judge's own closing summary (either direction)."""
    s = summary(raw)
    if not s or correct is None:
        return False
    if correct is False:
        return bool(POS.search(s)) and not NEG.search(FINE.sub(" ", s))
    return bool(NEG_STRICT.search(FINE.sub(" ", s))) and not POS.search(s)


def summary(raw: str) -> str:
    parts = re.split(r"</judge_thinking>|</thinking>", raw or "", flags=re.I)
    if len(parts) < 2:
        return ""
    return re.sub(r"\n\s*(?:yes|no)\s*$", "", parts[-1].strip(), flags=re.I).strip()


def main():
    out = {}
    for f in sorted(glob.glob(str(HERE / "results/*/judged_*.jsonl"))):
        bench, arm = Path(f).parent.name, Path(f).stem.removeprefix("judged_")
        rows = [json.loads(l) for l in open(f)]
        wrong = [r for r in rows if r.get("correct") is False and "judge_raw" in r]
        key = lambda r: r.get("qid") or r.get("questionId") or r.get("id")
        hits = [key(r) for r in wrong if contradicts(r["judge_raw"], False)]
        rev = [key(r) for r in rows if r.get("correct") is True and contradicts(r.get("judge_raw", ""), True)]
        if wrong:
            out[f"{bench}/{arm}"] = {"no_but_summary_matches": hits, "yes_but_summary_wrong": rev}
            print(f"{bench:13} {arm:20} wrong {len(wrong):4}  'no' against its own summary: {len(hits):2}   "
                  f"'yes' against its own summary: {len(rev)}")
    (HERE / "work/judge_contradictions.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
