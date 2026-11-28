"""Replay the full-precision Colab evaluation of the saved DINOv2 fine-tune."""
import csv
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from finetune import DS, EVAL_TF, Net


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("The recorded full-precision replay used CUDA.")
    root = Path("data")
    with (root/"splits.csv").open(newline="") as file:
        manifest = list(csv.DictReader(file))
    labels = sorted({r["label"] for r in manifest})
    rows = [r for r in manifest if r["split"] == "test"]
    model = Net(len(labels)).cuda()
    model.load_state_dict(torch.load("results/finetune_best.pt", map_location="cuda"))
    model.eval()
    loader = DataLoader(DS(rows, labels, EVAL_TF, str(root)), batch_size=64, shuffle=False, num_workers=2)
    output = []
    with torch.no_grad():
        for images, targets in loader:
            scores, predicted = model(images.cuda()).softmax(dim=1).max(dim=1)
            for target, pred, score in zip(targets.tolist(), predicted.tolist(), scores.tolist()):
                row = rows[len(output)]
                if row["label"] != labels[target]:
                    raise ValueError("Test image order changed")
                output.append((row["path"], row["label"], labels[pred], round(score, 4)))
    with Path("results/test_predictions_dinov2_finetuned.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["path","label","pred","conf"])
        writer.writerows(output)


if __name__ == "__main__":
    main()
