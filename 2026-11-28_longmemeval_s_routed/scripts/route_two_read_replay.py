#!/usr/bin/env python3
"""Replay "escalate when unsure" with two screening reads instead of three, from recorded answers and labels only.

    python3 -I scripts/route_two_read_replay.py [OUT.json]      (from this folder; needs numpy)

PiyAPI-Route (run E, lme500_esc) read every question three times with gpt-5-mini (B: effort low, default context;
C: effort medium, larger context; D: effort minimal, default context) and re-read with gpt-5 the 76 questions whose
three final answers did not all agree (out/agree_BCD.jsonl, gold-free, compare_answers.py). The agreement file keeps
which reads agree with which, so for any two of the reads the questions where THOSE two disagree are known, and they are
a subset of the 76 that gpt-5 already answered and the official judge already labelled. Every answer in a two-read
policy therefore already exists with an official label: this replay calls no model and estimates nothing.

Policy for a pair (X, Y): answer with X's answer, except where X and Y disagree, answer with gpt-5's. Cost at list
price (gpt-5-mini $0.25/$2.00, gpt-5 $1.25/$10.00 per million input/output tokens), per 1,000 questions: both screening
reads on every question plus gpt-5 on the disagreements, from each run's recorded token counts. The comparer
(gpt-oss-120b on Groq's free tier) is left out, as it is for the three-read figure. Scores use compute_metrics.py's
definitions (bootstrap 10,000, seed 42; task average = mean of the six type accuracies).
"""
import json
import os
import statistics as st
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
# Release layout: the recorded answers, agreement files and official labels sit in ../data under their original names.
OUT = os.path.join(HERE, "..", "data")
TYPES = ["single-session-user", "single-session-assistant", "single-session-preference",
         "multi-session", "knowledge-update", "temporal-reasoning"]
MINI, GPT5 = (0.25, 2.00), (1.25, 10.00)


def labels(run):
    rows = (json.loads(l) for l in open(os.path.join(OUT, "official_judge", run, "labels.jsonl")))
    return {r["question_id"]: bool(r["autoeval_label"]["label"]) for r in rows}


def tokens(run_file):
    out = {}
    for line in open(os.path.join(OUT, run_file)):
        r = json.loads(line)
        L = r.get("L") or {}
        out[r["qid"]] = (L.get("in_tok") or 0, L.get("out_tok") or 0)
    return out


def cost(tok, price, qids):
    return sum(tok[q][0] * price[0] + tok[q][1] * price[1] for q in qids if q in tok) / 1e6


def boot_ci(x, b=10_000, seed=42):
    x = np.asarray(x, dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(x), size=(b, len(x)))
    m = x[idx].mean(axis=1)
    return [round(float(np.percentile(m, 2.5)) * 100, 2), round(float(np.percentile(m, 97.5)) * 100, 2)]


def main(dst=None):
    # Question types come from the recorded answers (the dataset itself is not redistributed here).
    items = {r["qid"]: {"question_type": r["type"]} for r in map(json.loads, open(os.path.join(OUT, "lme500_g5m_L.jsonl")))}
    prefix = json.load(open(os.path.join(OUT, "full500_prefix_map.json")))
    untouched = {q for q, p in prefix.items() if p.startswith("r13_")}
    lab = {"B": labels("lme500_g5m_L"), "C": labels("lme500_lg_g5m_med"), "D": labels("lme500_g5m_min_L")}
    esc = labels("lme500_esc")  # B's labels outside the 76, gpt-5's inside
    tok = {"B": tokens("lme500_g5m_L.jsonl"), "C": tokens("lme500_lg_g5m_med.jsonl"),
           "D": tokens("lme500_g5m_min_L.jsonl")}
    tok_g5 = tokens("lme500_esc_g5_lg.jsonl")
    agree = {r["qid"]: r for r in map(json.loads, open(os.path.join(OUT, "agree_BCD.jsonl")))}
    letter = {"B": "a", "C": "b", "D": "c"}  # agree_BCD.jsonl run names
    three = {q for q, r in agree.items() if not r["all_agree"]}
    assert len(three) == 76 and all(q in tok_g5 for q in three)
    qids = sorted(lab["B"])

    def same(q, x, y):
        return any(letter[x] in g and letter[y] in g for g in agree[q]["groups"])

    def result(name, screens, escalated):
        # The answer is the first screening read's, except where the reads disagree (gpt-5's there).
        first = screens[0]
        final = {q: (esc[q] if q in escalated else lab[first][q]) for q in qids}
        by = {t: [final[q] for q in qids if items[q]["question_type"] == t] for t in TYPES}
        screen = sum(cost(tok[s], MINI, qids) for s in screens)
        answer_pass = cost(tok[first], MINI, [q for q in qids if q not in escalated]) + cost(tok_g5, GPT5, escalated)
        tok_final = [tok_g5[q][0] if q in escalated else tok[first][q][0] for q in qids]
        return {
            "policy": name, "screening_reads": screens, "escalated": len(escalated),
            "correct": sum(final.values()), "acc": round(100 * sum(final.values()) / 500, 2),
            "ci": boot_ci([final[q] for q in qids]),
            "task_avg": round(st.mean(100 * sum(v) / len(v) for v in by.values()), 2),
            "by_type": {t: sum(v) for t, v in by.items()},
            "abstention": sum(final[q] for q in qids if q.endswith("_abs")),
            "untouched150": sum(final[q] for q in untouched),
            "reader_input_tokens_mean": round(st.mean(tok_final)),
            "cost_per_1k_answer_pass": round(2 * answer_pass, 2),
            "cost_per_1k_total": round(2 * (screen + cost(tok_g5, GPT5, escalated)), 2),
        }

    rows = [result("one read (B), no routing", ["B"], set()),
            result("three reads B, C, D (run E, as reported)", ["B", "C", "D"], three)]
    for x, y in (("B", "D"), ("B", "C"), ("C", "D")):
        rows.append(result(f"two reads {x}, {y}", [x, y], {q for q in three if not same(q, x, y)}))
    # The pairs above read two-read agreement off the THREE-way comparison, whose comparer also saw C's answer. A real
    # two-read policy compares only its two answers: out/agree_BD_2way.jsonl (compare_answers.py on B and D alone,
    # gpt-oss-120b on Groq's free tier, 28 Nov). Its disagreements outside the 76 have no recorded gpt-5 answer; they
    # keep B's answer here, and `unread` lists them with the bounds a gpt-5 read could move the score to.
    two_path = os.path.join(OUT, "agree_BD_2way.jsonl")
    if os.path.exists(two_path):
        two = {r["qid"]: r for r in map(json.loads, open(two_path))}
        flagged = {q for q, r in two.items() if not r["all_agree"]}
        # route2_finish.sh reads the flagged questions outside the 76 with gpt-5 and grades them officially; once those
        # labels exist they replace the first read's answer, and the policy is exact.
        finish = os.path.join(OUT, "official_judge", "route2_g5_11", "labels.jsonl")
        if os.path.exists(finish):
            for r in map(json.loads, open(finish)):
                esc[r["question_id"]] = bool(r["autoeval_label"]["label"])
            for q, t in tokens("route2_g5_lg_11.jsonl").items():
                tok_g5[q] = t
        read_by_g5 = flagged & (three | set(tok_g5))
        row = result("two reads B, D, two-way comparison", ["B", "D"], read_by_g5)
        unread = sorted(flagged - read_by_g5)
        row["escalated"] = len(flagged)
        row["unread"] = unread
        row["bounds_if_unread_escalated"] = [row["correct"] - sum(lab["B"][q] for q in unread),
                                             row["correct"] + sum(1 for q in unread if not lab["B"][q])]
        # cost: gpt-5 on every flagged question, at the mean cost of the recorded ones for the unread
        g5_mean = cost(tok_g5, GPT5, three) / len(three)
        row["cost_per_1k_total"] = round(2 * (cost(tok["B"], MINI, qids) + cost(tok["D"], MINI, qids)
                                              + cost(tok_g5, GPT5, read_by_g5) + g5_mean * len(unread)), 2)
        rows.append(row)
    for r in rows:
        print(f"{r['policy']:42s} escalated {r['escalated']:3d}  correct {r['correct']}  {r['ci']}  task avg "
              f"{r['task_avg']}  abs {r['abstention']}/30  untouched {r['untouched150']}/150  "
              f"${r['cost_per_1k_total']}/1k (answer pass ${r['cost_per_1k_answer_pass']})")
    if dst:
        json.dump(rows, open(dst, "w"), indent=1)
        print("->", dst)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:2]))
