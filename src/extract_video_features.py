"""Frozen clip features for the EPIC-KITCHENS action subset (data/epic/clips.csv).

For each clip, NF frames are sampled uniformly with OpenCV.
  vjepa2 : facebook/vjepa2-vitl-fpc64-256 (ViT-L, 300M, self-supervised video), 256x256 input.
           last_hidden_state (T/2 * 16*16 tokens, 1024) -> spatially avg-pooled to 4x4 per
           temporal slot -> tokens (T/2*16, 1024) saved fp16 for an attentive probe; plus mean token.
  dinov2 : facebook/dinov2-small per frame (224 centre crop) -> CLS per frame (NF, 384).
Saves features/video_<model>.npz
"""
import argparse, csv, os, time
import numpy as np, cv2, torch
import torch.nn.functional as F

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

def sample_frames(path, nf, size):
    """Uniformly sample nf frames; resize short side to size*8/7 (292 for 256, 256 for 224,
    matching the HF processors), centre-crop size x size, ImageNet-normalise."""
    cap = cv2.VideoCapture(path); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n <= 0:  # fallback: count by decoding
        n = 0
        while cap.grab(): n += 1
        cap.release(); cap = cv2.VideoCapture(path)
    want = np.linspace(0, n - 1, nf).round().astype(int)
    need = set(want.tolist()); got = {}; i = 0; last = None
    while i <= want[-1]:
        ok, f = cap.read()
        if not ok: break
        last = f
        if i in need: got[i] = f
        i += 1
    cap.release()
    out = []
    for j in want:
        f = got.get(j, last)  # if the container over-reports frame count, reuse last decoded frame
        f = cv2.cvtColor(f, cv2.COLOR_BGR2RGB); h, w = f.shape[:2]; s = round(size * 8 / 7) / min(h, w)
        f = cv2.resize(f, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        h, w = f.shape[:2]; y0, x0 = (h - size) // 2, (w - size) // 2
        t = torch.from_numpy(f[y0:y0 + size, x0:x0 + size].copy()).permute(2, 0, 1).float() / 255
        out.append((t - MEAN) / STD)
    return torch.stack(out), n  # (T,3,S,S)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["vjepa2", "dinov2"], required=True)
    ap.add_argument("--nf", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--csv", default="data/epic/clips.csv")
    a = ap.parse_args()
    torch.set_num_threads(os.cpu_count())
    rows = list(csv.DictReader(open(a.csv)))
    if a.limit: rows = rows[:a.limit]
    if a.model == "vjepa2":
        from transformers import AutoModel
        m = AutoModel.from_pretrained("facebook/vjepa2-vitl-fpc64-256").eval(); size = 256
    else:
        from transformers import AutoModel
        m = AutoModel.from_pretrained("facebook/dinov2-small").eval(); size = 224
    dev = "cuda" if torch.cuda.is_available() else "cpu"; m.to(dev)
    toks, means, ys, sp, paths = [], [], [], [], []
    t_model = 0.0; t0 = time.time()
    for k, r in enumerate(rows):
        x, n = sample_frames(os.path.join("data/epic", r["path"]), a.nf, size); x = x.to(dev)
        t1 = time.time()
        with torch.inference_mode():
            if a.model == "vjepa2":
                h = m(pixel_values_videos=x.unsqueeze(0), skip_predictor=True).last_hidden_state[0]  # (T/2*256, 1024)
                T2 = a.nf // 2
                g = h.view(T2, 16, 16, -1).permute(0, 3, 1, 2)                   # (T/2, D, 16, 16)
                g = F.adaptive_avg_pool2d(g, 4).flatten(2).permute(0, 2, 1)       # (T/2, 16, D)
                tok = g.reshape(-1, g.shape[-1]); mean = h.mean(0)
            else:
                tok = m(pixel_values=x).pooler_output                            # (T, 384) CLS per frame
                mean = tok.mean(0)
        t_model += time.time() - t1
        toks.append(tok.half().cpu().numpy()); means.append(mean.float().cpu().numpy())
        ys.append(r["label"]); sp.append(r["split"]); paths.append(r["path"])
        if k % 20 == 0: print(f"{k}/{len(rows)} {time.time()-t0:.0f}s", flush=True)
    tot = time.time() - t0
    print(f"{a.model}: {len(rows)} clips x {a.nf} frames; total {tot:.1f}s, model-only {t_model:.1f}s "
          f"({t_model/len(rows):.2f} s/clip), token shape {toks[0].shape}")
    if not a.limit:
        os.makedirs("features", exist_ok=True)
        np.savez_compressed(f"features/video_{a.model}.npz", tokens=np.stack(toks), mean=np.stack(means),
                            y=np.array(ys), split=np.array(sp), path=np.array(paths),
                            seconds_total=tot, seconds_model=t_model, nf=a.nf)

if __name__ == "__main__":
    main()
