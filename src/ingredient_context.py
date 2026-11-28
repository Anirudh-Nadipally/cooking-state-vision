"""Replay a frozen image classifier with ingredient metadata. Python standard library only."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


def rows(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def load_inputs(split_file, prediction_file):
    """Join by image ID. The policy only receives the noun and predicted state."""
    unique = {}
    duplicates = 0
    for item in rows(split_file):
        key = item["path"]
        if key in unique:
            if unique[key] != item:
                raise ValueError(f"Inconsistent metadata or split overlap for {key}")
            duplicates += 1
        unique[key] = item
    train = defaultdict(Counter)
    test = {}
    for item in unique.values():
        if item["split"] == "train":
            train[item["noun"]][item["label"]] += 1
        elif item["split"] == "test":
            test[item["path"]] = item

    predictions = rows(prediction_file)
    if len(predictions) != len(test) or {p["path"] for p in predictions} != set(test):
        raise ValueError("Predictions must cover every unique test image exactly once.")
    for item in predictions:
        source = test[item["path"]]
        if item["label"] != source["label"]:
            raise ValueError(f"Label mismatch for {item['path']}")
        item["noun"] = source["noun"]
        item["confidence"] = float(item["conf"])
        if not 0 <= item["confidence"] <= 1:
            raise ValueError("Invalid confidence")
    return train, predictions, duplicates


def majority(counts):
    return min(counts, key=lambda label: (-counts[label], label))


def scores(pairs, total):
    kept = [(label, pred) for label, pred in pairs if pred is not None]
    correct = sum(label == pred for label, pred in kept)
    return dict(accepted=len(kept), deferred=total-len(kept), correct=correct,
                incorrect=len(kept)-correct, coverage=len(kept)/total,
                accepted_accuracy=correct/len(kept) if kept else None)


def replay(train, data):
    """Post-hoc evaluation. No threshold is fitted. Confidence ranking matches coverage."""
    n = len(data)
    prior = {noun: majority(counts) for noun, counts in train.items()}
    frequencies = {noun: sum(counts.values()) for noun, counts in train.items()}
    predictions = defaultdict(list)
    support_rows = []
    for item in data:
        y, pred, noun = item["label"], item["pred"], item["noun"]
        supported = pred in train.get(noun, {})
        predictions["vision"].append((y, pred))
        predictions["ingredient_only"].append((y, prior.get(noun)))
        predictions["ingredient_gate"].append((y, pred if supported else None))
        predictions["ingredient_fallback"].append((y, prior[noun] if noun in prior and not supported else pred))
        support_rows.append(supported)

    k = sum(support_rows)
    ranked = sorted(data, key=lambda item: (-item["confidence"], hashlib.sha256(item["path"].encode()).digest()))
    predictions["confidence_matched"] = [(item["label"], item["pred"]) for item in ranked[:k]]
    metrics = {name: scores(pairs, n) for name, pairs in predictions.items()}
    repairs = sum(raw != y and new == y for (y, raw), (_, new) in
                  zip(predictions["vision"], predictions["ingredient_fallback"]))
    regressions = sum(raw == y and new != y for (y, raw), (_, new) in
                      zip(predictions["vision"], predictions["ingredient_fallback"]))

    # Integrate over all incorrect ingredient tags, weighted by training frequency.
    # Expected counts can be fractional. Ground truth is only used in scoring.
    mass, kept_right, fallback_right = 0., 0., 0.
    for item in data:
        noun, pred, y = item["noun"], item["pred"], item["label"]
        other_mass = sum(frequencies.values()) - frequencies.get(noun, 0)
        if other_mass == 0:
            raise ValueError("Wrong-tag control requires at least two training ingredients.")
        for other, weight in frequencies.items():
            if other == noun:
                continue
            probability = weight / other_mass
            accepts = pred in train[other]
            mass += probability * accepts
            kept_right += probability * (accepts and pred == y)
            alternative = pred if accepts else prior[other]
            fallback_right += probability * (alternative == y)
    clean = metrics["ingredient_fallback"]["accepted_accuracy"]
    raw = metrics["vision"]["accepted_accuracy"]
    wrong = fallback_right/n
    crossover = (clean-raw)/(clean-wrong) if clean != wrong else None
    pairs = {(item["noun"], item["label"]) for item in data}
    return {
        "test_images": n, "metrics": metrics,
        "test_ingredient_state_pairs": len(pairs),
        "pairs_previously_seen": sum(label in train.get(noun, {}) for noun, label in pairs),
        "fallback_repairs": repairs, "fallback_regressions": regressions,
        "wrong_tag_sensitivity": {
            "wrong_tag_gate_coverage": mass/n,
            "wrong_tag_gate_accepted_accuracy": kept_right/mass if mass else None,
            "wrong_tag_fallback_accuracy": wrong,
            "wrong_tag_fraction_at_fallback_break_even": crossover if crossover is not None and 0 <= crossover <= 1 else None,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path,
                        default=Path(__file__).resolve().parents[1] / "results")
    args = parser.parse_args()
    files = [args.results_dir / name for name in ("splits.csv", "test_predictions_dinov2_vits14.csv")]
    train, data, duplicates = load_inputs(*files)
    result = replay(train, data)
    result["duplicate_manifest_rows_collapsed"] = duplicates
    result["unique_training_paths"] = sum(sum(counts.values()) for counts in train.values())
    result["input_sha256"] = {file.name: hashlib.sha256(file.read_bytes()).hexdigest() for file in files}
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
