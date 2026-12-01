"""Tests for the harness's no-model checks (standard library only).

  python3 -m unittest benchmarks/vendor_parity/test_checks.py -v
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import read_jsonl, write_jsonl  # noqa: E402
from judge_consistency import contradicts, summary  # noqa: E402
from locomo_depth_sweep import DATE_NOTE, arm_options, evidence_state  # noqa: E402
from lme_depth_sweep import evidence_all  # noqa: E402


def verdict(summary_text: str, label: str) -> str:
    return f"<judge_thinking>\nreasoning\n</judge_thinking>\n\n{summary_text}\n\n{label}"


class DateNotes(unittest.TestCase):
    def test_notes_removed(self):
        s = "our camping trip last year [≈2022] when we saw it; yesterday [2023-10-19] we left [≈2023-10, 2-3 weeks before]"
        self.assertEqual(DATE_NOTE.sub("", s), "our camping trip last year when we saw it; yesterday we left")

    def test_other_brackets_kept(self):
        s = "she said [Sharing image that shows a dog] and [this car]"
        self.assertEqual(DATE_NOTE.sub("", s), s)

    def test_locomo_evidence_found_through_a_note(self):
        turn = {(0, "D1:1"): "I'll always remember our camping trip last year when we saw the Perseid meteor shower."}
        r = {"conv": 0, "evidence": ["D1:1"],
             "user": "Melanie: I'll always remember our camping trip last year [≈2022] when we saw the Perseid meteor shower."}
        self.assertEqual(evidence_state(r, turn), "all")
        self.assertEqual(evidence_state({**r, "user": "nothing here"}, turn), "none")

    def test_lme_evidence_found_through_a_note(self):
        q = {"haystack_sessions": [[{"role": "user", "has_answer": True,
                                     "content": "I just got a smoker today and I'm excited to experiment with different woods."}]]}
        self.assertTrue(evidence_all(q, "User: I just got a smoker today [2023-03-15] and I'm excited to experiment with different woods."))
        self.assertFalse(evidence_all(q, "User: something else entirely"))


class Jsonl(unittest.TestCase):
    def test_line_separator_inside_json(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.jsonl"
            rows = [{"t": "a b"}, {"t": "c d"}]
            write_jsonl(p, rows)
            self.assertEqual(read_jsonl(p), rows)


class JudgeConsistency(unittest.TestCase):
    def test_no_against_matching_summary(self):
        raw = verdict("The response's core answer, the Grand Ballroom, matches the correct answer exactly. The added date "
                      "context is extra detail and does not conflict with the answer.", "no")
        self.assertTrue(contradicts(raw, False))

    def test_no_with_real_mismatch(self):
        raw = verdict("The response gives 3 days, which does not match the correct answer of 4.", "no")
        self.assertFalse(contradicts(raw, False))

    def test_no_with_hedge(self):
        raw = verdict("The response declines to link 500 to the album, so it does not clearly give the figure.", "no")
        self.assertFalse(contradicts(raw, False))

    def test_yes_with_approving_double_negative(self):
        raw = verdict("The core answer, 2014, is stated correctly. The additional details are not shown to be factually "
                      "wrong, so they do not make the response incorrect.", "yes")
        self.assertFalse(contradicts(raw, True))

    def test_yes_against_wrong_summary(self):
        raw = verdict("The response names Liverpool, which is wrong: the correct answer is Manchester City.", "yes")
        self.assertTrue(contradicts(raw, True))

    def test_no_against_same_as_correct(self):
        raw = verdict("The response names the same three languages as the correct answer (Ruby, Python, PHP). No "
                      "contradictions.", "no")
        self.assertTrue(contradicts(raw, False))

    def test_yes_with_contracted_double_negative(self):
        raw = verdict("The response identifies the same core fact as the correct answer. The added date isn't "
                      "contradicted by the reference, so it doesn't make the response wrong.", "yes")
        self.assertFalse(contradicts(raw, True))

    def test_no_summary_no_flag(self):
        self.assertEqual(summary('{"label": "WRONG"}'), "")
        self.assertFalse(contradicts('{"label": "WRONG"}', False))


class ArmOptions(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(arm_options("default"), {})
        self.assertEqual(arm_options("large"), {"readerClass": "large"})
        self.assertEqual(arm_options("k50"), {"topK": 50})
        self.assertEqual(arm_options("largek30"), {"readerClass": "large", "topK": 30})


if __name__ == "__main__":
    json  # keep the import used by readers of this file
    unittest.main()
