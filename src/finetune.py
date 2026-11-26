"""End-to-end fine-tune of DINOv2 ViT-S/14 on the cooking-state split (intended for a GPU, e.g. Kaggle/Colab T4).

Recipe: LP-FT (Kumar et al. 2022): the head is initialised from the val-tuned linear probe
(results/head_dinov2_vits14.pt, scaler folded in; falls back to a short head-only warm-up if
absent), then all layers are trained with layer-wise lr decay, AdamW,
cosine schedule, RandomResizedCrop/flip/colour-jitter, label smoothing, AMP on CUDA.
Model selection on val accuracy; test evaluated once at the end with the best checkpoint.

  python src/finetune.py --epochs 15 --bs 64            # GPU
  python src/finetune.py --smoke                         # CPU smoke test: tiny subset, few steps
"""
import argparse, csv, os, time, json, random
import numpy as np, torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
from PIL import Image
from sklearn.metrics import f1_score

IMAGENET = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
TRAIN_TF = T.Compose([T.RandomResizedCrop(224, scale=(0.5, 1.0)), T.RandomHorizontalFlip(),
                      T.ColorJitter(0.2, 0.2, 0.1), T.ToTensor(), T.Normalize(*IMAGENET)])
EVAL_TF = T.Compose([T.Resize(256, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224),
                     T.ToTensor(), T.Normalize(*IMAGENET)])

class DS(Dataset):
    def __init__(self, rows, labels, tf, root): self.r, self.l, self.tf, self.root = rows, labels, tf, root
    def __len__(self): return len(self.r)
    def __getitem__(self, i):
        im = Image.open(os.path.join(self.root, self.r[i]["path"])); im.draft("RGB", (448, 448))
        return self.tf(im.convert("RGB")), self.l.index(self.r[i]["label"])

class Net(nn.Module):
    def __init__(self, n):
        super().__init__()
        from transformers import AutoModel
        self.b = AutoModel.from_pretrained("facebook/dinov2-small"); self.h = nn.Linear(384, n)
    def forward(self, x): return self.h(self.b(pixel_values=x).pooler_output)

def param_groups(net, lr, decay=0.75):
    layers = net.b.encoder.layer; L = len(layers); groups = [{"params": net.h.parameters(), "lr": lr * 10}]
    groups.append({"params": list(net.b.embeddings.parameters()), "lr": lr * decay ** L})
    for i, blk in enumerate(layers): groups.append({"params": blk.parameters(), "lr": lr * decay ** (L - 1 - i)})
    groups.append({"params": net.b.layernorm.parameters(), "lr": lr})
    return groups

@torch.no_grad()
def evaluate(net, dl, dev):
    net.eval(); P, Y = [], []
    for x, y in dl:
        with torch.autocast(dev, enabled=dev == "cuda"): P.append(net(x.to(dev)).argmax(1).cpu())
        Y.append(y)
    P, Y = torch.cat(P).numpy(), torch.cat(Y).numpy()
    return float((P == Y).mean()), float(f1_score(Y, P, average="macro"))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data"); ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--warmup_head_epochs", type=int, default=-1, help="-1: 0 if --init_head exists else 1")
    ap.add_argument("--init_head", default="results/head_dinov2_vits14.pt")
    ap.add_argument("--bs", type=int, default=64); ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--workers", type=int, default=2); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="CPU smoke test: 96 train / 48 val / 48 test images, 1+1 epochs")
    a = ap.parse_args()
    torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rows = list(csv.DictReader(open(os.path.join(a.data, "splits.csv"))))
    labels = sorted(set(r["label"] for r in rows))
    sp = {s: [r for r in rows if r["split"] == s] for s in ["train", "val", "test"]}
    if a.smoke:
        rng = random.Random(0); sp = {s: rng.sample(v, n) for (s, v), n in zip(sp.items(), [96, 48, 48])}
        a.epochs, a.bs = 2, 16
    mk = lambda s, tf, sh: DataLoader(DS(sp[s], labels, tf, a.data), a.bs, shuffle=sh, num_workers=a.workers,
                                      pin_memory=dev == "cuda", drop_last=sh and not a.smoke)
    dtr, dva, dte = mk("train", TRAIN_TF, True), mk("val", EVAL_TF, False), mk("test", EVAL_TF, False)
    net = Net(len(labels))
    init = os.path.exists(a.init_head)
    if init:
        h = torch.load(a.init_head); assert list(h["labels"]) == labels, "label order mismatch"
        with torch.no_grad(): net.h.weight.copy_(h["weight"]); net.h.bias.copy_(h["bias"])
    if a.warmup_head_epochs < 0: a.warmup_head_epochs = 0 if init else 1
    net = net.to(dev)
    print(f"head init from linear probe: {init}; head-only warm-up epochs: {a.warmup_head_epochs}")
    if init:  # sanity: before any training, val acc should match the linear probe's val acc
        print({"epoch": -1, "val_acc_before_training": evaluate(net, dva, dev)})
    opt = torch.optim.AdamW(param_groups(net, a.lr), weight_decay=0.05)
    base = [g["lr"] for g in opt.param_groups]
    steps = a.epochs * len(dtr); scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    lossf = nn.CrossEntropyLoss(label_smoothing=0.1)
    best, step, log = -1, 0, []
    t0 = time.time()
    for ep in range(a.epochs):
        head_only = ep < a.warmup_head_epochs
        for p in net.b.parameters(): p.requires_grad = not head_only
        net.train(); tl = 0
        for x, y in dtr:
            f = 0.5 * (1 + np.cos(np.pi * step / steps))
            for g, b in zip(opt.param_groups, base): g["lr"] = b * f
            with torch.autocast(dev, enabled=dev == "cuda"): loss = lossf(net(x.to(dev)), y.to(dev))
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tl += loss.item(); step += 1
        va, vf = evaluate(net, dva, dev)
        log.append({"epoch": ep, "head_only": head_only, "train_loss": tl / len(dtr), "val_acc": va, "val_f1": vf,
                    "elapsed_s": time.time() - t0})
        print(log[-1], flush=True)
        if va > best: best = va; torch.save(net.state_dict(), "results/finetune_best.pt")
    net.load_state_dict(torch.load("results/finetune_best.pt")); ta, tf_ = evaluate(net, dte, dev)
    res = {"device": dev, "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else None, "smoke": a.smoke,
           "n_train": len(sp["train"]), "n_val": len(sp["val"]), "n_test": len(sp["test"]),
           "best_val_acc": best, "test_acc": ta, "test_macro_f1": tf_, "epochs": log, "args": vars(a)}
    json.dump(res, open("results/finetune_smoke.json" if a.smoke else "results/finetune.json", "w"), indent=1)
    print("TEST", ta, tf_)

if __name__ == "__main__":
    main()
