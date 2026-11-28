"""The comparator must pay the same validation coverage cost as the image-detail rule."""
import csv
import gzip
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from detail_gate import decision, replay
from visibility_gate import CONDITIONS, FIELDS, MODELS


class DetailGateTest(unittest.TestCase):
    def test_rejection_reason_and_equality_boundary(self):
        self.assertEqual(decision(.99,.01,.5,.1),"defer_low_detail")
        self.assertEqual(decision(.49,.5,.5,.1),"defer_low_confidence")
        self.assertEqual(decision(.5,.1,.5,.1),"accept")

    def test_same_clean_validation_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with gzip.open(root/"image_detail.csv.gz","wt",newline="") as image_file, gzip.open(
                    root/"visibility_scores.csv.gz","wt",newline="") as score_file:
                images = csv.writer(image_file)
                scores = csv.writer(score_file)
                images.writerow(["path","split","condition","detail"])
                scores.writerow(FIELDS)
                for split in ("val","test"):
                    for condition in (("clean",) if split=="val" else CONDITIONS):
                        for index, (conf, detail) in enumerate(((.2,.3),(.4,.4),(.6,.5),(.8,.01))):
                            key = f"{split}/{index}"
                            images.writerow([key,split,condition,detail])
                            for model in MODELS:
                                scores.writerow([key,split,model,condition,"raw","raw",conf])
            result = replay(root)["models"]["finetuned"]
            self.assertEqual(result["confidence_min"],.5)
            self.assertEqual(result["joint_validation_accepted"],1)
            self.assertEqual(result["matched_validation_accepted"],1)
            self.assertEqual(result["matched_confidence_min"],.8)
