"""Robot decision-making analysis on held-out test predictions (zero external deps).

Computes three controller-relevant metrics that top-1 accuracy hides:
  1. Selective prediction (Risk-Coverage curve + AURC): how much accuracy rises when
     the robot acts autonomously only above a confidence threshold and defers/holds
     heat on uncertain frames.
  2. Confidence calibration (10-bin ECE + reliability diagram): whether softmax
     probabilities can be trusted by a downstream controller.
  3. Ingredient-shift audit (per-ingredient accuracy for nouns with n >= 15): which
     ingredients have strong visual state cues vs. which require temperature/time
     sensor fusion.

Outputs:
  - results/robot_decision_analysis.json
  - results/figures/robot_control_analysis.svg
"""
import csv
import json
import math
import os
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
FIGURES = os.path.join(RESULTS, "figures")

MODELS = [
    ("dinov2_vits14", "DINOv2 ViT-S/14", "#0f766e"),
    ("clip_vitb32", "CLIP ViT-B/32", "#2563eb"),
    ("resnet50_in1k", "ResNet-50 IN1k", "#d97706"),
]


def load_preds(model_key):
    path = os.path.join(RESULTS, f"test_predictions_{model_key}.csv")
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            fn = os.path.basename(r["path"])
            noun = fn.split("__")[0].lower() if "__" in fn else "unknown"
            rows.append({
                "path": r["path"],
                "noun": noun,
                "label": r["label"],
                "pred": r["pred"],
                "conf": float(r["conf"]),
                "correct": int(r["label"] == r["pred"]),
            })
    return rows


def compute_ece(rows, n_bins=10):
    bins = [[] for _ in range(n_bins)]
    for r in rows:
        idx = min(n_bins - 1, int(r["conf"] * n_bins))
        bins[idx].append(r)
    n = len(rows)
    ece = 0.0
    bin_stats = []
    for i, b in enumerate(bins):
        lo, hi = i / n_bins, (i + 1) / n_bins
        if not b:
            bin_stats.append({"bin": [lo, hi], "n": 0, "acc": None, "conf": None})
            continue
        acc = sum(x["correct"] for x in b) / len(b)
        conf = sum(x["conf"] for x in b) / len(b)
        ece += (len(b) / n) * abs(acc - conf)
        bin_stats.append({"bin": [round(lo, 2), round(hi, 2)], "n": len(b), "acc": round(acc, 4), "conf": round(conf, 4)})
    return round(ece, 4), bin_stats


def compute_risk_coverage(rows):
    ordered = sorted(rows, key=lambda r: r["conf"], reverse=True)
    n = len(ordered)
    cum_correct = 0
    curve = []
    risks = []
    for i, r in enumerate(ordered, 1):
        cum_correct += r["correct"]
        cov = i / n
        acc = cum_correct / i
        risk = 1.0 - acc
        risks.append(risk)
        if i in {int(n * c) for c in [0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 1.0]} or i == n:
            curve.append({"coverage": round(cov, 4), "accuracy": round(acc, 4), "risk": round(risk, 4), "tau": round(r["conf"], 4), "n": i})
    aurc = sum(risks) / n
    # Key operating points
    ops = {}
    for target in [0.25, 0.50, 0.75, 1.00]:
        k = max(1, int(round(n * target)))
        sub = ordered[:k]
        ops[f"{int(target * 100)}pct"] = {
            "coverage": round(k / n, 4),
            "n": k,
            "tau": round(sub[-1]["conf"], 4),
            "accuracy": round(sum(x["correct"] for x in sub) / k, 4),
        }
    return round(aurc, 4), ops, curve


def compute_ingredient_breakdown(rows, min_n=15):
    by_noun = defaultdict(list)
    for r in rows:
        by_noun[r["noun"]].append(r)
    out = []
    for noun, items in by_noun.items():
        if len(items) < min_n:
            continue
        acc = sum(x["correct"] for x in items) / len(items)
        avg_conf = sum(x["conf"] for x in items) / len(items)
        states = sorted(set(x["label"] for x in items))
        out.append({
            "ingredient": noun,
            "n": len(items),
            "n_states": len(states),
            "accuracy": round(acc, 4),
            "avg_conf": round(avg_conf, 4),
        })
    out.sort(key=lambda x: x["accuracy"], reverse=True)
    return out


def compute_safety_stats(rows):
    burnt = [r for r in rows if r["label"] == "burnt"]
    pred_burnt = [r for r in rows if r["pred"] == "burnt"]
    tp = sum(1 for r in burnt if r["pred"] == "burnt")
    fp = sum(1 for r in pred_burnt if r["label"] != "burnt")
    fn = len(burnt) - tp
    correct_conf = [r["conf"] for r in rows if r["correct"]]
    wrong_conf = [r["conf"] for r in rows if not r["correct"]]
    return {
        "burnt_support": len(burnt),
        "burnt_tp": tp,
        "burnt_fn": fn,
        "burnt_fp": fp,
        "burnt_recall": round(tp / len(burnt), 4) if burnt else 0.0,
        "burnt_precision": round(tp / (tp + fp), 4) if (tp + fp) else 0.0,
        "mean_conf_correct": round(sum(correct_conf) / len(correct_conf), 4),
        "mean_conf_wrong": round(sum(wrong_conf) / len(wrong_conf), 4),
        "conf_separation": round((sum(correct_conf) / len(correct_conf)) - (sum(wrong_conf) / len(wrong_conf)), 4),
    }


def make_svg(summary, curves, dino_bins, ingredients):
    W, H = 1380, 460
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, Roboto, Helvetica, Arial, sans-serif">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        '<text x="24" y="34" font-size="18" font-weight="700" fill="#0f172a">Robot Controller Decision Analysis — Held-Out MIT-States Test Set (n = 802)</text>',
        '<text x="24" y="54" font-size="12" fill="#475569">Evaluating selective abstention (when to act vs. defer), confidence calibration (ECE), and per-ingredient visual reliability</text>',
    ]

    # --- Panel A: Selective Prediction (Accuracy vs Coverage) ---
    ax, ay, aw, ah = 62, 95, 360, 290
    svg.append(f'<text x="{ax}" y="{ay - 12}" font-size="13.5" font-weight="700" fill="#0f172a">A. Selective Prediction (Accuracy vs. Coverage)</text>')
    svg.append(f'<rect x="{ax}" y="{ay}" width="{aw}" height="{ah}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>')
    for yv in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        py = ay + ah - ((yv - 0.3) / 0.6) * ah
        svg.append(f'<line x1="{ax}" y1="{py:.1f}" x2="{ax + aw}" y2="{py:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        svg.append(f'<text x="{ax - 8}" y="{py + 4:.1f}" font-size="10.5" fill="#475569" text-anchor="end">{int(yv * 100)}%</text>')
    for xv in [0.2, 0.4, 0.6, 0.8, 1.0]:
        px = ax + ((xv - 0.1) / 0.9) * aw
        svg.append(f'<line x1="{px:.1f}" y1="{ay}" x2="{px:.1f}" y2="{ay + ah}" stroke="#e2e8f0" stroke-width="1"/>')
        svg.append(f'<text x="{px:.1f}" y="{ay + ah + 16}" font-size="10.5" fill="#475569" text-anchor="middle">{int(xv * 100)}%</text>')
    svg.append(f'<text x="{ax + aw / 2:.1f}" y="{ay + ah + 36}" font-size="11.5" font-weight="600" fill="#334155" text-anchor="middle">Coverage (% of frames robot acts on)</text>')
    svg.append(f'<text x="{ax - 44}" y="{ay + ah / 2:.1f}" font-size="11.5" font-weight="600" fill="#334155" text-anchor="middle" transform="rotate(-90 {ax - 44} {ay + ah / 2:.1f})">Selective Accuracy</text>')

    for key, label, color in MODELS:
        pts = []
        for pt in curves[key]:
            if pt["coverage"] < 0.1:
                continue
            px = ax + ((pt["coverage"] - 0.1) / 0.9) * aw
            py = ay + ah - ((min(0.9, max(0.3, pt["accuracy"])) - 0.3) / 0.6) * ah
            pts.append(f"{px:.1f},{py:.1f}")
        svg.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.6" points="{" ".join(pts)}"/>')

    # Annotate DINOv2 50% coverage operating point
    d50 = summary["models"]["dinov2_vits14"]["operating_points"]["50pct"]
    px50 = ax + ((d50["coverage"] - 0.1) / 0.9) * aw
    py50 = ay + ah - ((d50["accuracy"] - 0.3) / 0.6) * ah
    svg.append(f'<circle cx="{px50:.1f}" cy="{py50:.1f}" r="4.5" fill="#0f766e" stroke="#ffffff" stroke-width="1.5"/>')
    svg.append(f'<text x="{px50 + 8:.1f}" y="{py50 - 8:.1f}" font-size="10.5" font-weight="700" fill="#0f766e">50% cov: {d50["accuracy"]*100:.1f}% (τ={d50["tau"]:.2f})</text>')

    # Legend for Panel A
    ly = ay + 14
    for key, label, color in MODELS:
        aurc = summary["models"][key]["aurc"]
        svg.append(f'<line x1="{ax + aw - 178}" y1="{ly}" x2="{ax + aw - 160}" y2="{ly}" stroke="{color}" stroke-width="2.8"/>')
        svg.append(f'<text x="{ax + aw - 154}" y="{ly + 4}" font-size="10.5" fill="#1e293b">{label} (AURC {aurc:.3f})</text>')
        ly += 17

    # --- Panel B: Reliability Diagram (DINOv2 Calibration) ---
    bx, by, bw, bh = 505, 95, 340, 290
    dino_ece = summary["models"]["dinov2_vits14"]["ece"]
    svg.append(f'<text x="{bx}" y="{by - 12}" font-size="13.5" font-weight="700" fill="#0f172a">B. Confidence Calibration (DINOv2 ECE = {dino_ece:.3f})</text>')
    svg.append(f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>')
    for v in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        py = by + bh - v * bh
        px = bx + v * bw
        svg.append(f'<line x1="{bx}" y1="{py:.1f}" x2="{bx + bw}" y2="{py:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        svg.append(f'<text x="{bx - 8}" y="{py + 4:.1f}" font-size="10.5" fill="#475569" text-anchor="end">{int(v * 100)}%</text>')
        svg.append(f'<text x="{px:.1f}" y="{by + bh + 16}" font-size="10.5" fill="#475569" text-anchor="middle">{int(v * 100)}%</text>')
    # Perfect calibration diagonal
    svg.append(f'<line x1="{bx}" y1="{by + bh}" x2="{bx + bw}" y2="{by}" stroke="#64748b" stroke-width="1.5" stroke-dasharray="5,4"/>')
    svg.append(f'<text x="{bx + bw - 10}" y="{by + 18}" font-size="10" fill="#64748b" text-anchor="end">Perfect calibration</text>')

    for b in dino_bins:
        if b["n"] < 5 or b["acc"] is None:
            continue
        bar_x = bx + b["bin"][0] * bw + 3
        bar_w = (b["bin"][1] - b["bin"][0]) * bw - 6
        bar_h = b["acc"] * bh
        bar_y = by + bh - bar_h
        svg.append(f'<rect x="{bar_x:.1f}" y="{bar_y:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" fill="#0f766e" fill-opacity="0.78" stroke="#0f766e" stroke-width="1"/>')
        svg.append(f'<text x="{bar_x + bar_w/2:.1f}" y="{bar_y - 4:.1f}" font-size="9.5" fill="#0f172a" text-anchor="middle">n={b["n"]}</text>')

    svg.append(f'<text x="{bx + bw / 2:.1f}" y="{by + bh + 36}" font-size="11.5" font-weight="600" fill="#334155" text-anchor="middle">Predicted Top-1 Confidence</text>')
    svg.append(f'<text x="{bx - 42}" y="{by + bh / 2:.1f}" font-size="11.5" font-weight="600" fill="#334155" text-anchor="middle" transform="rotate(-90 {bx - 42} {by + bh / 2:.1f})">Empirical Accuracy</text>')

    # --- Panel C: Per-Ingredient Reliability (Vision-Primary vs Sensor-Fallback) ---
    cx, cy, cw, ch = 945, 95, 405, 290
    svg.append(f'<text x="{cx}" y="{cy - 12}" font-size="13.5" font-weight="700" fill="#0f172a">C. Per-Ingredient Accuracy (DINOv2, n ≥ 15)</text>')
    svg.append(f'<rect x="{cx}" y="{cy}" width="{cw}" height="{ch}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>')

    # Pick top 6 and bottom 6 ingredients so chart is crisp and readable
    if len(ingredients) > 12:
        shown = ingredients[:6] + ingredients[-6:]
    else:
        shown = ingredients
    row_h = ch / max(1, len(shown))
    mean_acc = summary["models"]["dinov2_vits14"]["full_acc"]
    mx = cx + mean_acc * cw
    svg.append(f'<line x1="{mx:.1f}" y1="{cy}" x2="{mx:.1f}" y2="{cy + ch}" stroke="#64748b" stroke-width="1.3" stroke-dasharray="4,3"/>')

    for i, item in enumerate(shown):
        ry = cy + i * row_h + 4
        rh = max(10, row_h - 8)
        rw = item["accuracy"] * cw
        color = "#0f766e" if item["accuracy"] >= mean_acc else "#dc2626"
        svg.append(f'<rect x="{cx}" y="{ry:.1f}" width="{rw:.1f}" height="{rh:.1f}" fill="{color}" fill-opacity="0.82"/>')
        svg.append(f'<text x="{cx - 6}" y="{ry + rh * 0.76:.1f}" font-size="10.5" fill="#1e293b" text-anchor="end">{item["ingredient"]}</text>')
        svg.append(f'<text x="{cx + rw + 6:.1f}" y="{ry + rh * 0.76:.1f}" font-size="10" font-weight="600" fill="#1e293b">{item["accuracy"]*100:.0f}% (n={item["n"]})</text>')

    for xv in [0.0, 0.25, 0.5, 0.75, 1.0]:
        px = cx + xv * cw
        svg.append(f'<text x="{px:.1f}" y="{cy + ch + 16}" font-size="10.5" fill="#475569" text-anchor="middle">{int(xv * 100)}%</text>')
    svg.append(f'<text x="{cx + cw / 2:.1f}" y="{cy + ch + 36}" font-size="11.5" font-weight="600" fill="#334155" text-anchor="middle">Test Accuracy (dashed = 49.6% overall; red = sensor-fusion priority)</text>')

    svg.append("</svg>")
    os.makedirs(FIGURES, exist_ok=True)
    out_svg = os.path.join(FIGURES, "robot_control_analysis.svg")
    with open(out_svg, "w") as f:
        f.write("\n".join(svg))
    return out_svg


def main():
    summary = {"test_n": 802, "models": {}}
    curves = {}
    dino_bins = None
    dino_ingredients = None

    for key, label, _ in MODELS:
        rows = load_preds(key)
        full_acc = round(sum(r["correct"] for r in rows) / len(rows), 4)
        ece, bins = compute_ece(rows)
        aurc, ops, curve = compute_risk_coverage(rows)
        safety = compute_safety_stats(rows)
        curves[key] = curve
        summary["models"][key] = {
            "label": label,
            "full_acc": full_acc,
            "ece": ece,
            "aurc": aurc,
            "operating_points": ops,
            "safety": safety,
        }
        if key == "dinov2_vits14":
            dino_bins = bins
            dino_ingredients = compute_ingredient_breakdown(rows, min_n=15)

    summary["dinov2_calibration_bins"] = dino_bins
    summary["dinov2_ingredient_breakdown_min15"] = dino_ingredients

    out_json = os.path.join(RESULTS, "robot_decision_analysis.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)

    out_svg = make_svg(summary, curves, dino_bins, dino_ingredients)
    print(f"Wrote {out_json} and {out_svg}")
    print(json.dumps({
        "models": {k: {kk: vv for kk, vv in v.items() if kk != "safety"} for k, v in summary["models"].items()},
        "dinov2_safety": summary["models"]["dinov2_vits14"]["safety"],
        "top_3_ingredients": dino_ingredients[:3],
        "bottom_3_ingredients": dino_ingredients[-3:],
    }, indent=2))


if __name__ == "__main__":
    main()
