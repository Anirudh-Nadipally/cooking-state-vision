"""Figures + comparison table from results/*.json: confusion matrix, failure grid, table."""
import json, glob, os, csv, collections
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

def confusion_png(res, out):
    cm = np.array(res["confusion"]); labels = res["labels"]
    cmn = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if cm[i, j]: ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                                 color="white" if cmn[i, j] > .5 else "black")
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    ax.set_title(f"{res['backbone']} linear probe, test n={res['n_test']}\n"
                 f"acc {res['test_acc']:.3f}  macro-F1 {res['test_macro_f1']:.3f} (row-normalised colour, counts shown)")
    fig.tight_layout(); fig.savefig(out, dpi=130); plt.close(fig)

def failure_grid(pred_csv, out, n=24):
    rows = [r for r in csv.DictReader(open(pred_csv)) if r["label"] != r["pred"]]
    rows.sort(key=lambda r: -float(r["conf"]))  # most confident mistakes first
    rows = rows[:n]; cols = 6; nr = (len(rows) + cols - 1) // cols
    fig, axs = plt.subplots(nr, cols, figsize=(cols * 2.4, nr * 2.7))
    for ax in axs.flat: ax.axis("off")
    for ax, r in zip(axs.flat, rows):
        im = Image.open(os.path.join("data", r["path"])); im.draft("RGB", (256, 256))
        im = im.convert("RGB"); im.thumbnail((224, 224)); ax.imshow(im)
        noun = os.path.basename(r["path"]).split("__")[0]
        ax.set_title(f"true {r['label']} ({noun})\npred {r['pred']} {float(r['conf']):.2f}", fontsize=7.5)
    fig.suptitle("Most confident test-set mistakes (DINOv2 linear probe)", fontsize=10)
    fig.tight_layout(); fig.savefig(out, dpi=120); plt.close(fig)

def paired(a, b, n=2000, seed=0):
    """Paired comparison of two backbones' test predictions: acc diff (a-b) with bootstrap CI,
    and exact McNemar p-value on discordant pairs."""
    from scipy.stats import binomtest
    A = {r["path"]: r["label"] == r["pred"] for r in csv.DictReader(open(f"results/test_predictions_{a}.csv"))}
    B = {r["path"]: r["label"] == r["pred"] for r in csv.DictReader(open(f"results/test_predictions_{b}.csv"))}
    k = sorted(A); ca = np.array([A[x] for x in k]); cb = np.array([B[x] for x in k])
    rng = np.random.default_rng(seed); diffs = []
    for _ in range(n):
        i = rng.integers(0, len(k), len(k)); diffs.append(ca[i].mean() - cb[i].mean())
    n01, n10 = int((~ca & cb).sum()), int((ca & ~cb).sum())
    p = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
    return ca.mean() - cb.mean(), np.percentile(diffs, 2.5), np.percentile(diffs, 97.5), n10, n01, p

def top_confusions(res, k=8):
    cm = np.array(res["confusion"]); L = res["labels"]; pairs = []
    for i in range(len(L)):
        for j in range(len(L)):
            if i != j and cm[i, j]: pairs.append((int(cm[i, j]), L[i], L[j], cm[i].sum()))
    return sorted(pairs, reverse=True)[:k]

if __name__ == "__main__":
    os.makedirs("results/figures", exist_ok=True)
    allres = {os.path.basename(f)[13:-5]: json.load(open(f)) for f in sorted(glob.glob("results/linear_probe_*.json"))}
    lines = ["| backbone (frozen) | feat dim | test acc [95% CI] | test macro-F1 [95% CI] | val acc | extract s/img (CPU) |", "|---|---|---|---|---|---|"]
    for b, r in allres.items():
        confusion_png(r, f"results/figures/confusion_{b}.png")
        per = r["feature_extraction_seconds_all_images"] / (r["n_train"] + r["n_val"] + r["n_test"])
        lines.append(f"| {b} | {r['feature_dim']} | {r['test_acc']:.3f} [{r['test_acc_ci95'][0]:.3f}, {r['test_acc_ci95'][1]:.3f}] | "
                     f"{r['test_macro_f1']:.3f} [{r['test_macro_f1_ci95'][0]:.3f}, {r['test_macro_f1_ci95'][1]:.3f}] | {r['val_acc']:.3f} | {per*1000:.0f} ms |")
    if os.path.exists("results/test_predictions_dinov2_vits14.csv"):
        failure_grid("results/test_predictions_dinov2_vits14.csv", "results/figures/failures_dinov2_vits14.png")
    out = ["## Image probe comparison (held-out test split)", "", *lines, ""]
    if os.path.exists("results/clip_zero_shot.json"):
        z = json.load(open("results/clip_zero_shot.json"))
        out += [f"CLIP ViT-B/32 zero-shot (prompt ensemble, no training): test acc {z['test_acc']:.3f}, macro-F1 {z['test_macro_f1']:.3f}", ""]
    out += ["### Paired comparisons vs DINOv2 (same 802 test images)", "",
            "| A vs B | acc diff A-B [95% paired bootstrap CI] | A right/B wrong | A wrong/B right | McNemar exact p |", "|---|---|---|---|---|"]
    for b in allres:
        if b == "dinov2_vits14": continue
        d_, lo, hi, n10, n01, pv = paired("dinov2_vits14", b)
        out.append(f"| dinov2_vits14 vs {b} | {d_:+.3f} [{lo:+.3f}, {hi:+.3f}] | {n10} | {n01} | {pv:.3g} |")
    out.append("")
    if "dinov2_vits14" in allres:
        r = allres["dinov2_vits14"]
        out += ["## DINOv2 per-class (test)", "", "| class | precision | recall | F1 | support |", "|---|---|---|---|---|"]
        for c in r["labels"]:
            p = r["per_class"][c]; out.append(f"| {c} | {p['precision']:.3f} | {p['recall']:.3f} | {p['f1-score']:.3f} | {int(p['support'])} |")
        out += ["", "## DINOv2 top confusions (true -> predicted, count / class support)", ""]
        out += [f"- {t} -> {p}: {n}/{s}" for n, t, p, s in top_confusions(r)]
    open("results/image_probe_summary.md", "w").write("\n".join(out) + "\n")
    print("\n".join(out))
