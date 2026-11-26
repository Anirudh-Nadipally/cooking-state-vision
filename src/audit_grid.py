"""Grid of N random held-out test images with their dataset label, for an informal label-quality audit."""
import csv, random, os, sys
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image
n = int(sys.argv[1]) if len(sys.argv) > 1 else 48; seed = int(sys.argv[2]) if len(sys.argv) > 2 else 123
rows = [r for r in csv.DictReader(open("data/splits.csv")) if r["split"] == "test"]
rows = random.Random(seed).sample(rows, n); cols = 8
fig, axs = plt.subplots(n // cols, cols, figsize=(cols * 2, n // cols * 2.2))
for i, (ax, r) in enumerate(zip(axs.flat, rows)):
    im = Image.open("data/" + r["path"]); im.draft("RGB", (200, 200)); im = im.convert("RGB"); im.thumbnail((160, 160))
    ax.imshow(im); ax.axis("off"); ax.set_title(f"#{i} {r['label']} ({r['noun']})", fontsize=7)
fig.tight_layout(); fig.savefig(f"results/figures/label_audit_seed{seed}.png", dpi=90)
with open(f"results/label_audit_seed{seed}.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["idx", "path", "label", "noun", "audit"]); [w.writerow([i, r["path"], r["label"], r["noun"], ""]) for i, r in enumerate(rows)]
