"""Extract frozen DINOv2 ViT-S/14 CLS features for every image in data/splits.csv.

Saves features/<backbone>.npz with X (N x D float32), y, split, path.
Images that fail to decode are skipped and listed.
"""
import argparse, csv, time, os
import numpy as np, torch
from PIL import Image
from torchvision import transforms as T

IMAGENET = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
CLIP_NORM = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)

def make_tf(norm):
    return T.Compose([T.Resize(256, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224),
                      T.ToTensor(), T.Normalize(*norm)])

TF = make_tf(IMAGENET)

def load_backbone(name):
    if name == "dinov2_vits14":
        from transformers import AutoModel
        m = AutoModel.from_pretrained("facebook/dinov2-small").eval()
        return m, lambda x: m(pixel_values=x).pooler_output  # CLS token after final layernorm
    if name == "clip_vitb32":
        from transformers import CLIPVisionModelWithProjection
        m = CLIPVisionModelWithProjection.from_pretrained("openai/clip-vit-base-patch32").eval()
        return m, lambda x: m(pixel_values=x).image_embeds  # 512-d projected image embedding
    if name == "resnet50_in1k":
        import torchvision
        m = torchvision.models.resnet50(weights="IMAGENET1K_V2").eval(); m.fc = torch.nn.Identity()
        return m, m  # 2048-d global-average-pooled features
    raise ValueError(name)

NORMS = {"dinov2_vits14": IMAGENET, "clip_vitb32": CLIP_NORM, "resnet50_in1k": IMAGENET}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="dinov2_vits14")
    ap.add_argument("--data", default="data")
    ap.add_argument("--limit", type=int, default=0, help="only first N rows (timing)")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=0, help="shard end row (0 = all); shards are merged by merge_shards()")
    a = ap.parse_args()
    torch.set_num_threads(os.cpu_count())
    rows = list(csv.DictReader(open(os.path.join(a.data, "splits.csv"))))
    if a.limit: rows = rows[:a.limit]
    sharded = bool(a.end)
    if sharded: rows = rows[a.start:a.end]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, fwd = load_backbone(a.backbone); model.to(dev)
    tf = make_tf(NORMS[a.backbone])
    feats, keep, bad = [], [], []
    t0 = time.time(); batch, brow = [], []
    def flush():
        with torch.inference_mode():
            feats.append(fwd(torch.stack(batch).to(dev)).float().cpu().numpy())
        keep.extend(brow); batch.clear(); brow.clear()
    for r in rows:
        try:
            im = Image.open(os.path.join(a.data, r["path"]))
            im.draft("RGB", (448, 448))  # JPEG DCT downscale on decode: big speed/memory win, still >=256px
            batch.append(tf(im.convert("RGB"))); brow.append(r)
        except Exception as e:
            bad.append((r["path"], str(e)[:80]))
        if len(batch) == a.bs: flush()
    if batch: flush()
    dt = time.time() - t0
    X = np.concatenate(feats)
    print(f"{a.backbone}: {len(X)} images, dim {X.shape[1]}, {dt:.1f}s total, {1000*dt/len(X):.1f} ms/img "
          f"(CPU threads={torch.get_num_threads()}, bs={a.bs}, incl. JPEG decode), skipped {len(bad)}")
    for b in bad: print("  skipped", b)
    if not a.limit:
        os.makedirs("features", exist_ok=True)
        out = f"features/{a.backbone}" + (f".shard{a.start:05d}" if sharded else "") + ".npz"
        np.savez_compressed(out, X=X, y=np.array([r["label"] for r in keep]),
                            split=np.array([r["split"] for r in keep]), path=np.array([r["path"] for r in keep]),
                            seconds=dt)

if __name__ == "__main__":
    main()


def merge_shards(backbone):
    import glob
    fs = sorted(glob.glob(f"features/{backbone}.shard*.npz"))
    ds = [np.load(f) for f in fs]
    np.savez_compressed(f"features/{backbone}.npz", **{k: np.concatenate([d[k] for d in ds]) for k in ["X", "y", "split", "path"]},
                        seconds=sum(float(d["seconds"]) for d in ds))
    for f in fs: os.remove(f)
    print("merged", len(fs), "shards")
