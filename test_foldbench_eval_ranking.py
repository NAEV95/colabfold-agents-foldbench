"""Regression tests for top_samples() ranking_score conflict handling in foldbench_eval.py."""
import unittest

from foldbench_eval import top_samples


class TopSamplesRankingConflictTests(unittest.TestCase):
    def test_finite_vs_missing_or_nonfinite_ranking_score_raises(self):
        for bad in ("", "nan", "inf", "-inf"):
            rows = [
                {"pdb_id": "7abc", "seed": "42", "sample": "0", "ranking_score": "0.85"},
                {"pdb_id": "7abc", "seed": "42", "sample": "0", "ranking_score": bad},
            ]
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "conflicting ranking_score"):
                top_samples(rows)

    def test_missing_before_finite_ranking_score_raises(self):
        rows = [
            {"pdb_id": "7abc", "seed": "42", "sample": "0", "ranking_score": ""},
            {"pdb_id": "7abc", "seed": "42", "sample": "0", "ranking_score": "0.85"},
        ]
        with self.assertRaisesRegex(ValueError, "conflicting ranking_score"):
            top_samples(rows)

    def test_all_unranked_rows_for_same_sample_still_valid(self):
        rows = [
            {"pdb_id": "7abc", "seed": "42", "sample": "0", "ranking_score": ""},
            {"pdb_id": "7abc", "seed": "42", "sample": "0", "ranking_score": "nan"},
        ]
        best, unranked = top_samples(rows)
        self.assertEqual(best, {})
        self.assertEqual(unranked, ["7abc"])

    def test_consistent_finite_rows_still_pick_best(self):
        rows = [
            {"pdb_id": "7abc", "seed": "42", "sample": "0", "ranking_score": "0.70"},
            {"pdb_id": "7abc", "seed": "42", "sample": "0", "ranking_score": "0.70"},
            {"pdb_id": "7abc", "seed": "42", "sample": "1", "ranking_score": "0.90"},
        ]
        best, unranked = top_samples(rows)
        self.assertEqual(best, {"7abc": (42, 1)})
        self.assertEqual(unranked, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
