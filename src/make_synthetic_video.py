"""Build a SYNTHETIC test video with frame-level ground truth from held-out TEST images only.

Why: no public video with frame-level labels for these 12 states fits this time budget.
This is a controlled check of whether temporal smoothing reduces per-frame flicker; it is
not evidence of real-video accuracy.

Each segment = one cooking-state, shown via several different test images of that state;
every image is held for `hold` frames, and each frame gets an independent random crop,
scale, brightness/contrast change, blur and sensor-like noise, so consecutive frames differ
like a shaky handheld/robot camera would. Segment order follows plausible cooking
progressions (e.g. raw -> sliced -> browned -> burnt).
"""
import csv, random, json, argparse
import numpy as np, cv2

SEQS = [["raw", "sliced", "diced", "cooked", "browned", "burnt"],
        ["peeled", "pureed_mashed", "whipped"],
        ["crushed", "melted", "caramelized"]]

def jitter(img, rng, size=360):
    h, w = img.shape[:2]; s = rng.uniform(0.7, 0.95); ch, cw = int(h * s), int(w * s)
    y0, x0 = rng.integers(0, h - ch + 1), rng.integers(0, w - cw + 1)
    f = cv2.resize(img[y0:y0 + ch, x0:x0 + cw], (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    f = f * rng.uniform(0.75, 1.25) + rng.uniform(-25, 25)          # contrast / brightness
    if rng.random() < 0.3: f = cv2.GaussianBlur(f, (5, 5), rng.uniform(0.5, 2.0))  # motion/defocus-ish
    f = f + rng.normal(0, 8, f.shape)                                   # sensor noise
    return np.clip(f, 0, 255).astype(np.uint8)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--imgs_per_segment", type=int, default=3)
    ap.add_argument("--hold", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/synthetic_cooking.mp4")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed); prng = random.Random(a.seed)
    rows = [r for r in csv.DictReader(open("data/splits.csv")) if r["split"] == "test"]
    by = {}
    for r in rows: by.setdefault(r["label"], []).append(r["path"])
    vw = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), 2, (360, 360))
    gt = []
    for seq in SEQS:
        for lab in seq:
            for p in prng.sample(by[lab], a.imgs_per_segment):
                img = cv2.imread("data/" + p)
                for _ in range(a.hold):
                    vw.write(jitter(img, rng)); gt.append(lab)
    vw.release()
    json.dump({"fps": 2, "labels": gt, "note": "synthetic, built from held-out test images"},
              open(a.out.replace(".mp4", "_gt.json"), "w"))
    print(f"{len(gt)} frames, {len(set(gt))} states -> {a.out}")

if __name__ == "__main__":
    main()
