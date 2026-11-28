"""Paired image bootstrap for accuracy at fixed coverage on saved predictions."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read_predictions(path):
    with path.open(newline="", encoding="utf8") as handle:
        rows = list(csv.DictReader(handle))
    by_path = {r["path"]: r for r in rows}
    if len(by_path) != len(rows):
        raise ValueError(f"Duplicate image ID in {path}")
    return by_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    parser.add_argument("--resamples", type=int, default=5000)
    args = parser.parse_args()
    frozen, tuned = [read_predictions(args.results_dir / f"test_predictions_dinov2_{name}.csv")
                     for name in ("vits14", "finetuned")]
    if set(frozen) != set(tuned) or any(row["label"] != tuned[key]["label"] for key, row in frozen.items()):
        raise ValueError("Test paths and ground truth must match in both runs.")
    keys = list(frozen)
    total = len(keys)
    counts = [total, total // 2, total // 4]
    correct = np.array([[rows[key]["pred"] == rows[key]["label"] for key in keys] for rows in (frozen, tuned)])
    conf = np.array([[float(rows[key]["conf"]) for key in keys] for rows in (frozen, tuned)])
    # For equal rounded confidence, prefer the earlier row in the frozen test manifest.
    rank = np.argsort(-conf, axis=1, kind="stable")
    hits = np.take_along_axis(correct, rank, axis=1).cumsum(axis=1)
    report = {}
    for k in counts:
        report[str(k)] = dict(frozen_correct=int(hits[0, k-1]), tuned_correct=int(hits[1, k-1]),
                              accepted_by_both=len(set(rank[0,:k]).intersection(rank[1,:k])))
    # One multinomial draw supplies the same resampled images for both policies.
    # Rank stays fixed per image; multiplicity determines the cutoff each time.
    rng = np.random.default_rng(0)
    delta = {k: [] for k in counts}
    for _ in range(args.resamples):
        freq = rng.multinomial(total, np.full(total, 1/total))
        multiplicity = freq[rank]
        running = multiplicity.cumsum(axis=1)
        cumulative_hits = (multiplicity*np.take_along_axis(correct, rank, axis=1)).cumsum(axis=1)
        for k in counts:
            cut = (running >= k).argmax(axis=1)
            idx = np.arange(2)
            over = running[idx,cut]-k
            hit_count = cumulative_hits[idx,cut] - over*correct[idx,rank[idx,cut]]
            delta[k].append(float((hit_count[1]-hit_count[0])/k))
    for k in counts:
        report[str(k)]["paired_image_bootstrap_95ci_delta_pp"] = (100*np.percentile(delta[k],[2.5,97.5])).round(2).tolist()
    canonical = json.loads((args.results_dir/"finetune.json").read_text())
    print(json.dumps(dict(test_images=total, bootstrap_resamples=args.resamples,
                          training_evaluation_correct=round(total*canonical["test_acc"]),
                          csv_fixes=int((~correct[0] & correct[1]).sum()),
                          csv_regressions=int((correct[0] & ~correct[1]).sum()),
                          ranked_csv_comparison=report), indent=2))


if __name__ == "__main__":
    main()
