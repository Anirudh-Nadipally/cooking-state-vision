"""Markdown table + confusion figure for results/video_probe.json."""
import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = json.load(open("results/video_probe.json"))
rows = ["| features (frozen) | probe | test acc | test macro-F1 | C (grouped CV) / CV acc |", "|---|---|---|---|---|"]
for name, r in R.items():
    tag = {"vjepa2": "V-JEPA 2 ViT-L (16 frames, 256px)", "dinov2": "DINOv2 ViT-S/14 per frame (16 frames, 224px)"}[name]
    lm = r["linear_mean"]; rows.append(f"| {tag} | linear, mean-pooled tokens | {lm['test_acc']:.3f} | {lm['test_macro_f1']:.3f} | {lm['C']} / {lm['cv_acc']:.3f} |")
    if "linear_mean_std" in r:
        l2 = r["linear_mean_std"]; rows.append(f"| {tag} | linear, [mean, std] over time | {l2['test_acc']:.3f} | {l2['test_macro_f1']:.3f} | {l2['C']} / {l2['cv_acc']:.3f} |")
    at = r["attentive"]
    rows.append(f"| {tag} | attentive probe ({at['seeds']} seeds) | {at['test_acc_mean']:.3f} +- {at['test_acc_std']:.3f} | {at['test_macro_f1_mean']:.3f} +- {at['test_macro_f1_std']:.3f} | fixed recipe |")
open("results/video_probe_summary.md", "w").write("\n".join(rows) + "\n"); print("\n".join(rows))
fig, axs = plt.subplots(1, len(R), figsize=(5.2 * len(R), 4.6))
for ax, (name, r) in zip(np.atleast_1d(axs), R.items()):
    cm = np.array(r["confusion_linear_mean"]); L = r["labels"]
    ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
    for i in range(len(L)):
        for j in range(len(L)): ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=9)
    ax.set_xticks(range(len(L))); ax.set_xticklabels(L, rotation=30, ha="right"); ax.set_yticks(range(len(L))); ax.set_yticklabels(L)
    ax.set_title(f"{name} linear probe (mean tokens)\nacc {r['linear_mean']['test_acc']:.3f}, n_test={r['n_test']}"); ax.set_xlabel("predicted"); ax.set_ylabel("true")
fig.tight_layout(); fig.savefig("results/figures/confusion_video_probe.png", dpi=120)
