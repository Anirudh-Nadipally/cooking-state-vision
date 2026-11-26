"""Aggregate synthetic-video smoothing results over seeds (mean +- std)."""
import json, glob, numpy as np
fs = sorted(glob.glob("results/synth/synthetic_seed*_smoothing.json")); R = [json.load(open(f)) for f in fs]
out = {"n_videos": len(R), "frames_per_video": R[0]["frames"], "true_switches_per_video": R[0]["true_state_switches"], "methods": {}}
for m in R[0]["methods"]:
    acc = [r["methods"][m]["frame_acc"] for r in R]; sw = [r["methods"][m]["state_switches"] for r in R]
    out["methods"][m] = {"frame_acc_mean": float(np.mean(acc)), "frame_acc_std": float(np.std(acc)), "frame_acc_per_seed": acc,
                         "switches_mean": float(np.mean(sw)), "switches_std": float(np.std(sw))}
json.dump(out, open("results/video_smoothing_summary.json", "w"), indent=1)
print(f"{len(R)} synthetic videos x {out['frames_per_video']} frames; true switches/video = {out['true_switches_per_video']}")
for m, v in out["methods"].items():
    print(f"| {m} | {v['frame_acc_mean']:.3f} +- {v['frame_acc_std']:.3f} | {v['switches_mean']:.1f} +- {v['switches_std']:.1f} |")
