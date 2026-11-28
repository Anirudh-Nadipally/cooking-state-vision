"""Checks the fixed threshold and paired error accounting without a model download."""
import csv
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from visibility_gate import CONDITIONS, FIELDS, MODELS, summarize


class VisibilityReplayTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "scores.csv"
        self.rows = []
        for model in MODELS:
            self.rows.extend([
                ["v1", "val", model, "clean", "raw", "raw", 0.4],
                ["v2", "val", model, "clean", "raw", "raw", 0.6],
            ])
            for condition in CONDITIONS:
                cases = [("t1", "raw", 0.8), ("t2", "sliced", 0.4)]
                if condition == "dim":
                    cases = [("t1", "sliced", 0.7), ("t2", "raw", 0.5)]
                if condition == "blank":
                    cases = [("t1", "raw", 0.2), ("t2", "raw", 0.2)]
                for key, pred, confidence in cases:
                    self.rows.append([key, "test", model, condition, "raw", pred, confidence])

    def replay(self):
        with self.path.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(FIELDS)
            writer.writerows(self.rows)
        return summarize(self.path)

    def test_fixed_threshold_and_silent_errors(self):
        report = self.replay()["finetuned"]
        self.assertEqual(report["threshold"], 0.5)
        self.assertEqual(report["validation_accepted"], 1)
        dim = report["conditions"]["dim"]
        self.assertEqual((dim["accepted"], dim["accepted_wrong"]), (2, 1))
        self.assertEqual(dim["clean_accepted_correct_to_accepted_wrong"], 1)
        self.assertIsNone(report["conditions"]["blank"]["accepted_accuracy"])

    def test_missing_test_example_invalidates_comparison(self):
        self.rows.pop()
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            self.replay()

    def test_split_overlap_is_rejected(self):
        for row in self.rows:
            if row[0] == "v1":
                row[0] = "t1"
        with self.assertRaisesRegex(ValueError, "disjoint"):
            self.replay()
