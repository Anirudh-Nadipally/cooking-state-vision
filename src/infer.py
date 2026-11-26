"""Cooking-state inference on a single image or a video file.

  python src/infer.py --image path.jpg
  python src/infer.py --video path.mp4 --fps 2 --out_csv results/video_preds.csv [--out_video annotated.mp4]
  python src/infer.py --video path.mp4 --onnx results/cooking_state_dinov2_vits14.onnx   # ONNX Runtime backend

Video: frames are sampled at --fps with OpenCV, classified independently, then smoothed over
time (EMA, causal majority vote, and EMA+hysteresis). Note the model was trained on still web
images, so video predictions are out-of-distribution; see README.
"""
import argparse, os, sys, time, json
import numpy as np, cv2, torch
from PIL import Image
sys.path.insert(0, os.path.dirname(__file__))
from model import PREPROCESS, CookingStateModel
from smoothing import ema, majority, hysteresis, n_switches

class Predictor:
    def __init__(self, head="results/head_dinov2_vits14.pt", onnx=None):
        self.labels = torch.load(head)["labels"]
        if onnx:
            import onnxruntime as ort
            so = ort.SessionOptions(); so.intra_op_num_threads = os.cpu_count()
            self.sess = ort.InferenceSession(onnx, so, providers=["CPUExecutionProvider"])
            self.run = lambda x: self.sess.run(None, {"pixel_values": x.numpy()})[0]
        else:
            self.m = CookingStateModel(head).eval()
            self.run = lambda x: self.m(x).numpy()
    def probs(self, pil_images):
        x = torch.stack([PREPROCESS(im.convert("RGB")) for im in pil_images])
        with torch.inference_mode(): z = self.run(x)
        z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)

def video_frames(path, fps):
    cap = cv2.VideoCapture(path); src = cap.get(cv2.CAP_PROP_FPS) or 30
    step = max(1, round(src / fps)); i = 0
    while True:
        ok, f = cap.read()
        if not ok: break
        if i % step == 0: yield i / src, f
        i += 1
    cap.release()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image"); ap.add_argument("--video")
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--alpha", type=float, default=0.3); ap.add_argument("--window", type=int, default=5)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--head", default="results/head_dinov2_vits14.pt"); ap.add_argument("--onnx")
    ap.add_argument("--out_csv"); ap.add_argument("--out_video")
    a = ap.parse_args()
    torch.set_num_threads(os.cpu_count())
    P = Predictor(a.head, a.onnx); L = P.labels
    if a.image:
        t = time.time(); p = P.probs([Image.open(a.image)])[0]; dt = time.time() - t
        for i in p.argsort()[::-1][:3]: print(f"{L[i]:15s} {p[i]:.3f}")
        print(f"({dt*1000:.0f} ms incl. preprocessing)")
        return
    ts, frames, probs = [], [], []
    t0 = time.time()
    for t, f in video_frames(a.video, a.fps):
        ts.append(t); frames.append(f)
        probs.append(P.probs([Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))])[0])
    dt = time.time() - t0; probs = np.array(probs)
    raw, e, mj, hy = probs.argmax(1), ema(probs, a.alpha), majority(probs, a.window), hysteresis(probs, a.alpha, a.k)
    print(f"{len(ts)} frames sampled at {a.fps} fps in {dt:.1f}s ({1000*dt/len(ts):.0f} ms/frame incl. decode)")
    print(f"state switches: raw={n_switches(raw)} ema={n_switches(e)} majority={n_switches(mj)} hysteresis={n_switches(hy)}")
    if a.out_csv:
        with open(a.out_csv, "w") as fh:
            fh.write("t_sec,raw,raw_conf,ema,majority,hysteresis\n")
            for i, t in enumerate(ts):
                fh.write(f"{t:.2f},{L[raw[i]]},{probs[i].max():.3f},{L[e[i]]},{L[mj[i]]},{L[hy[i]]}\n")
    if a.out_video:
        h, w = frames[0].shape[:2]
        vw = cv2.VideoWriter(a.out_video, cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (w, h))
        for i, f in enumerate(frames):
            f = f.copy()
            cv2.putText(f, f"raw: {L[raw[i]]} {probs[i].max():.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            cv2.putText(f, f"smoothed: {L[hy[i]]}", (10, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 0), 2)
            vw.write(f)
        vw.release()

if __name__ == "__main__":
    main()
