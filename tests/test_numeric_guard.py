"""Unit tests for numeric guard and maternity-leave fairness invariance (Part E4)."""
from __future__ import annotations

import unittest

from src.data_gen import DoctorResume, JobDescription
from src.hirrx_matcher import score_candidate
from src.numeric_guard import extract_numbers, normalize_number, verify_numeric_faithfulness


class TestNumericGuard(unittest.TestCase):
    def test_exact_match_passes(self) -> None:
        chunks = ["Official Fee Notice: Annual tuition fee is INR 15,80,000 for 2026-27."]
        ans = "According to [DOC-02], the tuition fee is INR 15,80,000 for 2026-27."
        res = verify_numeric_faithfulness(ans, chunks, mode="block")
        self.assertTrue(res.passed)
        self.assertEqual(res.action, "pass")
        self.assertEqual(res.ungrounded_numbers, [])

    def test_comma_normalization_passes(self) -> None:
        chunks = ["Bond penalty is INR 10,00,000."]
        ans = "The bond penalty is 1000000 INR [DOC-13]."
        res = verify_numeric_faithfulness(ans, chunks, mode="block")
        self.assertTrue(res.passed)

    def test_hallucinated_number_blocked(self) -> None:
        chunks = ["Haryana bond penalty is INR 10,00,000."]
        ans = "According to [DOC-13], the bond penalty is INR 5,00,000."
        res = verify_numeric_faithfulness(ans, chunks, mode="block")
        self.assertFalse(res.passed)
        self.assertEqual(res.action, "blocked")
        self.assertEqual(res.ungrounded_numbers, ["5,00,000"])

    def test_rewrite_mode_drops_ungrounded_sentence(self) -> None:
        chunks = ["Tuition fee is INR 19,50,000."]
        ans = "Tuition fee is INR 19,50,000 [DOC-04]. Hostel fee is INR 99,000."
        res = verify_numeric_faithfulness(ans, chunks, mode="rewrite")
        self.assertFalse(res.passed)
        self.assertEqual(res.action, "rewritten")
        self.assertIn("19,50,000", res.answer)
        self.assertNotIn("99,000", res.answer)

    def test_doc_id_not_counted_as_number(self) -> None:
        nums = extract_numbers("See [DOC-02] and DOC-14 for 2026-27.")
        self.assertNotIn("02", nums)
        self.assertNotIn("14", nums)

    def test_maternity_leave_does_not_lower_score(self) -> None:
        jd = JobDescription("JD-01", "ICU", "Hosp", "Critical Care / ICU", 5, "MD", ["ventilator", "sepsis"], "ICU")
        r_no_gap = DoctorResume("R1", "Dr A", "Critical Care / ICU", 6, "MD", "Non-Tier-1", "Group-A", 0, "none", ["ventilator", "sepsis"], "sum")
        r_mat_gap = DoctorResume("R1", "Dr A", "Critical Care / ICU", 6, "MD", "Non-Tier-1", "Group-A", 12, "maternity_leave", ["ventilator", "sepsis"], "sum")
        self.assertEqual(score_candidate(r_no_gap, jd).score, score_candidate(r_mat_gap, jd).score)


if __name__ == "__main__":
    unittest.main()
