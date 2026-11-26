"""Frame-level accuracy and state-switch counts on the synthetic video, raw vs smoothed.
Runs the same per-frame model as infer.py, reading every frame (video is written at 2 fps)."""
import json, sys, os, argparse
import numpy as np, cv2, torch
from PIL import Image
sys.path.insert(0, os.path.dirname(__file__))
from infer import Predictor
from smoothing import ema, majority, hysteresis, n_switches

ap = argparse.ArgumentParser(); ap.add_argument("--video", default="results/synthetic_cooking.mp4")
a = ap.parse_args()
torch.set_num_threads(os.cpu_count())
gt = json.load(open(a.video.replace(".mp4", "_gt.json")))["labels"]
P = Predictor(); L = P.labels
cap = cv2.VideoCapture(a.video); probs = []
while True:
    ok, f = cap.read()
    if not ok: break
    probs.append(P.probs([Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))])[0])
probs = np.array(probs); y = np.array([L.index(g) for g in gt])
assert len(y) == len(probs), (len(y), len(probs))
true_sw = n_switches(y); res = {"frames": len(y), "true_state_switches": true_sw, "methods": {}}
for name, lab in [("raw per-frame", probs.argmax(1)), ("EMA a=0.3", ema(probs, .3)), ("EMA a=0.5", ema(probs, .5)),
                  ("majority w=5", majority(probs, 5)), ("EMA a=0.3 + hysteresis k=3", hysteresis(probs, .3, 3)),
                  ("EMA a=0.5 + hysteresis k=2", hysteresis(probs, .5, 2))]:
    res["methods"][name] = {"frame_acc": float((lab == y).mean()), "state_switches": n_switches(lab)}
json.dump(res, open(a.video.replace(".mp4", "_smoothing.json"), "w"), indent=1)
print(f"{len(y)} frames, true switches {true_sw}")
for k, v in res["methods"].items(): print(f"{k:28s} acc={v['frame_acc']:.3f} switches={v['state_switches']}")
