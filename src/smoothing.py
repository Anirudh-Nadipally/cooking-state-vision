"""Temporal smoothing of per-frame class probabilities (T x K arrays)."""
import numpy as np

def ema(probs, alpha=0.3):
    """Exponential moving average of probabilities; alpha = weight of the newest frame."""
    out = np.empty_like(probs); s = probs[0]
    for t, p in enumerate(probs):
        s = alpha * p + (1 - alpha) * s if t else p; out[t] = s
    return out.argmax(1)

def majority(probs, window=5):
    """Causal majority vote over the last `window` per-frame argmax labels (ties -> most recent)."""
    lab = probs.argmax(1); out = np.empty_like(lab)
    for t in range(len(lab)):
        w = lab[max(0, t - window + 1): t + 1]
        cnt = np.bincount(w, minlength=probs.shape[1]); best = np.flatnonzero(cnt == cnt.max())
        out[t] = next(x for x in w[::-1] if x in best)
    return out

def hysteresis(probs, alpha=0.3, k=3):
    """EMA, then only switch the reported state after the new EMA argmax holds for k consecutive frames.
    This is what a robot controller wants: few spurious state flips."""
    e = ema(probs, alpha); out = np.empty_like(e); cur, run, cand = e[0], 0, e[0]
    for t, x in enumerate(e):
        if x == cur: run = 0
        else:
            run = run + 1 if x == cand else 1; cand = x
            if run >= k: cur, run = x, 0
        out[t] = cur
    return out

def n_switches(lab):
    return int((np.diff(lab) != 0).sum())
