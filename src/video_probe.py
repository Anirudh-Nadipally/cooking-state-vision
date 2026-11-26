"""Probes on frozen clip features for the 5-way EPIC-KITCHENS cooking-action subset.

Compares, on the same participant-disjoint split:
  - V-JEPA 2 ViT-L  : linear probe on mean-pooled tokens; attentive probe on pooled tokens
  - DINOv2 ViT-S/14 : linear probe on per-frame CLS mean (temporal mean pooling);
                      linear probe on [mean, std] over time; attentive probe over the frame tokens
Linear probes: logistic regression, C chosen by 5-fold grouped CV on train (groups = participant),
since there is no separate val split at this size. Attentive probe: one learnable query,
single-head cross-attention + linear; fixed recipe (no tuning on test), 5 seeds, mean +- std.
"""
import json, argparse
import numpy as np, torch, torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

def participants(paths): return np.array([p.split("/")[1] for p in paths])

def linear(Xtr, ytr, gtr, Xte, yte):
    best = None
    for C in [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]:
        pipe = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))
        s = cross_val_score(pipe, Xtr, ytr, groups=gtr, cv=GroupKFold(5)).mean()
        if best is None or s > best[1]: best = (C, s)
    pipe = make_pipeline(StandardScaler(), LogisticRegression(C=best[0], max_iter=5000)).fit(Xtr, ytr)
    p = pipe.predict(Xte)
    return {"C": best[0], "cv_acc": float(best[1]), "test_acc": float(accuracy_score(yte, p)),
            "test_macro_f1": float(f1_score(yte, p, average="macro")), "pred": p.tolist()}

class Attentive(nn.Module):
    def __init__(self, d, k, h=256):
        super().__init__()
        self.norm = nn.LayerNorm(d); self.proj = nn.Linear(d, h); self.q = nn.Parameter(torch.randn(1, 1, h) * 0.02)
        self.attn = nn.MultiheadAttention(h, 4, batch_first=True); self.out = nn.Linear(h, k); self.drop = nn.Dropout(0.2)
    def forward(self, x):
        z = self.proj(self.norm(x)); o, _ = self.attn(self.q.expand(len(z), -1, -1), z, z)
        return self.out(self.drop(o[:, 0]))

def attentive(Ttr, ytr, Tte, yte, k, seeds=5, epochs=60):
    accs, f1s = [], []
    for s in range(seeds):
        torch.manual_seed(s)
        m = Attentive(Ttr.shape[-1], k); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=0.05)
        Xt, Yt = torch.tensor(Ttr, dtype=torch.float32), torch.tensor(ytr)
        for ep in range(epochs):
            m.train(); perm = torch.randperm(len(Xt))
            for i in range(0, len(Xt), 32):
                b = perm[i:i + 32]; loss = nn.functional.cross_entropy(m(Xt[b]), Yt[b], label_smoothing=0.1)
                opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad(): p = m(torch.tensor(Tte, dtype=torch.float32)).argmax(1).numpy()
        accs.append(accuracy_score(yte, p)); f1s.append(f1_score(yte, p, average="macro"))
    return {"test_acc_mean": float(np.mean(accs)), "test_acc_std": float(np.std(accs)),
            "test_macro_f1_mean": float(np.mean(f1s)), "test_macro_f1_std": float(np.std(f1s)),
            "seeds": seeds, "epochs": epochs}

def main():
    torch.set_num_threads(2)
    res = {}
    for name in ["vjepa2", "dinov2"]:
        try: d = np.load(f"features/video_{name}.npz")
        except FileNotFoundError: print("missing", name); continue
        y, sp, paths = d["y"], d["split"], d["path"]; labels = sorted(set(y)); yi = np.array([labels.index(v) for v in y])
        tr, te = sp == "train", sp == "test"; g = participants(paths)
        tok = d["tokens"].astype(np.float32); mean = d["mean"]
        r = {"n_train": int(tr.sum()), "n_test": int(te.sum()), "labels": labels, "nf": int(d["nf"]),
             "model_seconds_per_clip": float(d["seconds_model"]) / len(y), "token_shape": list(tok.shape[1:])}
        r["linear_mean"] = linear(mean[tr], yi[tr], g[tr], mean[te], yi[te])
        if name == "dinov2":
            ms = np.concatenate([tok.mean(1), tok.std(1)], 1)
            r["linear_mean_std"] = linear(ms[tr], yi[tr], g[tr], ms[te], yi[te])
        r["attentive"] = attentive(tok[tr], yi[tr], tok[te], yi[te], len(labels))
        r["confusion_linear_mean"] = confusion_matrix(yi[te], r["linear_mean"]["pred"]).tolist()
        res[name] = r
        print(name, {k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != "pred"}) for k, v in r.items() if k not in ("confusion_linear_mean",)})
    json.dump(res, open("results/video_probe.json", "w"), indent=1)

if __name__ == "__main__":
    main()
