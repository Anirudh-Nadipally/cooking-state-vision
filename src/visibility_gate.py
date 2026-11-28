"""Test a validation-fitted confidence gate under controlled visibility loss.

Run in the repository root after preparing data and the fine-tuned checkpoint.
The --replay path uses only the Python standard library and recorded scores.
"""
import argparse
import csv
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

CONDITIONS = ("clean", "dim", "detail_56", "motion_15", "low_detail", "dim_low_detail", "blank")
MODELS = ("frozen", "finetuned")
FIELDS = ("path", "split", "model", "condition", "label", "pred", "confidence")


def transform(batch, condition):
    """Operate on normalized 224px crops. Dimming means multiplying sRGB values."""
    import torch.nn.functional as F
    from finetune import IMAGENET

    if condition == "blank":
        return batch.new_zeros(batch.shape)  # exactly the normalization mean
    if condition == "motion_15":
        # Horizontal 15-pixel box filter, with replicated boundaries.
        return F.avg_pool2d(F.pad(batch,(7,7,0,0),mode="replicate"), (1,15), stride=1)
    if condition in ("detail_56", "low_detail", "dim_low_detail"):
        size = 56 if condition == "detail_56" else 28
        small = F.interpolate(batch, size=(size, size), mode="area")
        batch = F.interpolate(small, size=(224, 224), mode="bilinear", align_corners=False)
    if condition in ("dim", "dim_low_detail"):
        mean, std = (batch.new_tensor(x).view(1, 3, 1, 1) for x in IMAGENET)
        batch = 0.45 * batch + (0.45 - 1) * mean / std
    return batch


def infer(score_path):
    import torch
    from torch.utils.data import DataLoader
    from finetune import DS, EVAL_TF, Net
    from model import CookingStateModel

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open("data/splits.csv", newline="") as stream:
        manifest = list(csv.DictReader(stream))
    labels = sorted({r["label"] for r in manifest})
    frozen = CookingStateModel()
    if labels != list(frozen.labels):
        raise ValueError("Frozen head has a different class order.")
    tuned = Net(len(labels))
    tuned.load_state_dict(torch.load("results/finetune_best.pt", map_location="cpu"))
    models = {"frozen": frozen.to(device).eval(), "finetuned": tuned.to(device).eval()}
    temporary = score_path.with_suffix(".tmp")
    with temporary.open("w", newline="") as stream, torch.inference_mode():
        writer = csv.writer(stream)
        writer.writerow(FIELDS)
        for split in ("val", "test"):
            rows = [r for r in manifest if r["split"] == split]
            loader = DataLoader(DS(rows, labels, EVAL_TF, "data"), batch_size=64, num_workers=2)
            offset = 0
            for x, y in loader:
                paths = [r["path"] for r in rows[offset:offset + len(y)]]
                truth = [labels[i] for i in y.tolist()]
                x = x.to(device)
                for condition in (("clean",) if split == "val" else CONDITIONS):
                    inputs = transform(x, condition)
                    for name, model in models.items():
                        scores, pred = model(inputs).softmax(1).max(1)
                        for key, label, cls, conf in zip(paths, truth, pred.tolist(), scores.tolist()):
                            writer.writerow([key, split, name, condition, label, labels[cls], conf])
                offset += len(y)
            print(f"Recorded {split}: {offset} distinct image paths", flush=True)
    temporary.replace(score_path)


def summarize(score_path):
    groups = defaultdict(dict)
    opener = gzip.open if score_path.suffix == ".gz" else open
    with opener(score_path, "rt", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            group = groups[row["model"], row["split"], row["condition"]]
            key = row["path"]
            score = float(row["confidence"])
            if key in group or not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError(f"Duplicate image or invalid confidence for {key}")
            group[key] = (row["label"], row["pred"], score)
    output = {}
    reference = groups[MODELS[0], "test", "clean"]
    for model in MODELS:
        validation = groups[model, "val", "clean"]
        clean = groups[model, "test", "clean"]
        if not clean or not validation or clean.keys() & validation.keys():
            raise ValueError("Validation and test must be nonempty and disjoint.")
        if clean.keys() != reference.keys() or any(clean[k][0] != reference[k][0] for k in clean):
            raise ValueError("Models must be evaluated on identical test images and labels.")
        reference_val = groups[MODELS[0], "val", "clean"]
        if validation.keys() != reference_val.keys() or any(validation[k][0] != reference_val[k][0] for k in validation):
            raise ValueError("Models must use identical validation images and labels.")
        threshold = median(row[2] for row in validation.values())
        conditions = {}
        for condition in CONDITIONS:
            current = groups[model, "test", condition]
            if clean.keys() != current.keys() or any(clean[k][0] != current[k][0] for k in clean):
                raise ValueError(f"Unpaired test images or labels in {model}/{condition}")
            accepted = correct = accepted_correct = silent = 0
            for key, (label, pred, conf) in current.items():
                accept = conf >= threshold
                correct += pred == label
                accepted += accept
                accepted_correct += accept and pred == label
                _, old_pred, old_conf = clean[key]
                silent += old_conf >= threshold and old_pred == label and accept and pred != label
            conditions[condition] = {
                "images": len(current), "full_correct": correct, "accepted": accepted,
                "deferred": len(current)-accepted, "accepted_correct": accepted_correct,
                "accepted_wrong": accepted-accepted_correct,
                "accepted_accuracy": accepted_correct/accepted if accepted else None,
                "clean_accepted_correct_to_accepted_wrong": silent,
            }
        output[model] = {"threshold": threshold, "validation_images": len(validation),
                         "validation_accepted": sum(row[2] >= threshold for row in validation.values()),
                         "conditions": conditions}
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true", help="Use recorded per-image scores.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    scores = args.results_dir / "visibility_scores.csv"
    if args.replay and not scores.exists():
        scores = scores.with_suffix(".csv.gz")
    elif not args.replay:
        infer(scores)
    report = summarize(scores)
    print(json.dumps(report, indent=2, allow_nan=False))
    (args.results_dir/"visibility_gate.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
