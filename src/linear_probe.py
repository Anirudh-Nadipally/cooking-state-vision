"""Linear probe (multinomial logistic regression) on frozen features.

Protocol: standardize on train; choose C on the val split; fit on train only;
evaluate once on the held-out test split. Also reports a 95% bootstrap CI
(1000 resamples of the test set) and saves a deployable torch head with the
scaler folded in, so backbone -> head is a single linear layer at inference.
"""
import argparse, json, time
import numpy as np, torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

def bootstrap_ci(y, p, fn, n=1000, seed=0):
    rng = np.random.default_rng(seed); idx = np.arange(len(y)); s = []
    for _ in range(n):
        b = rng.choice(idx, len(idx)); s.append(fn(y[b], p[b]))
    return [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="dinov2_vits14")
    a = ap.parse_args()
    d = np.load(f"features/{a.backbone}.npz")
    X, y, sp, paths = d["X"], d["y"], d["split"], d["path"]
    tr, va, te = sp == "train", sp == "val", sp == "test"
    sc = StandardScaler().fit(X[tr]); Xs = sc.transform(X)
    best, sweep = None, {}
    t0 = time.time()
    for C in [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]:
        clf = LogisticRegression(C=C, max_iter=5000).fit(Xs[tr], y[tr])
        acc = accuracy_score(y[va], clf.predict(Xs[va])); sweep[C] = acc
        print(f"C={C:<6} val_acc={acc:.4f}")
        if best is None or acc > best[1]: best = (C, acc, clf)
    train_s = time.time() - t0
    C, vacc, clf = best
    prob = clf.predict_proba(Xs[te]); pred = clf.classes_[prob.argmax(1)]
    labels = [str(c) for c in clf.classes_]
    mf1 = lambda a_, b_: f1_score(a_, b_, average="macro")
    res = {"backbone": a.backbone, "feature_dim": int(X.shape[1]), "C": C, "val_sweep": sweep, "val_acc": vacc,
           "test_acc": accuracy_score(y[te], pred), "test_acc_ci95": bootstrap_ci(y[te], pred, accuracy_score),
           "test_macro_f1": mf1(y[te], pred), "test_macro_f1_ci95": bootstrap_ci(y[te], pred, mf1),
           "n_train": int(tr.sum()), "n_val": int(va.sum()), "n_test": int(te.sum()),
           "feature_extraction_seconds_all_images": float(d["seconds"]), "probe_sweep_seconds": train_s,
           "labels": labels, "confusion": confusion_matrix(y[te], pred, labels=labels).tolist(),
           "per_class": classification_report(y[te], pred, digits=4, output_dict=True)}
    print(f"best C={C} val_acc={vacc:.4f} | TEST acc={res['test_acc']:.4f} {res['test_acc_ci95']} "
          f"macro-F1={res['test_macro_f1']:.4f} {res['test_macro_f1_ci95']}")
    print(classification_report(y[te], pred, digits=3))
    json.dump(res, open(f"results/linear_probe_{a.backbone}.json", "w"), indent=1)
    import csv
    with open(f"results/test_predictions_{a.backbone}.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["path", "label", "pred", "conf"])
        for pth, t, p_, pr in zip(paths[te], y[te], pred, prob.max(1)): w.writerow([pth, t, p_, f"{pr:.4f}"])
    # fold scaler into the linear layer: W' = W/sigma, b' = b - W' mu
    W = clf.coef_ / sc.scale_[None]; b = clf.intercept_ - W @ sc.mean_
    torch.save({"weight": torch.tensor(W, dtype=torch.float32), "bias": torch.tensor(b, dtype=torch.float32),
                "labels": labels, "backbone": a.backbone, "C": float(C)}, f"results/head_{a.backbone}.pt")

if __name__ == "__main__":
    main()
