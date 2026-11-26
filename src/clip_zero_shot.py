"""CLIP ViT-B/32 zero-shot on the same held-out test split (no training images used).

Uses the cached projected image embeddings from features/clip_vitb32.npz and text
embeddings of prompt templates, averaged over templates (prompt ensembling)."""
import json, numpy as np, torch
from transformers import CLIPModel, CLIPTokenizer
from sklearn.metrics import accuracy_score, f1_score

NAMES = {"browned": "browned", "burnt": "burnt", "caramelized": "caramelized", "cooked": "cooked",
         "crushed": "crushed", "diced": "diced", "melted": "melted", "peeled": "peeled",
         "pureed_mashed": "pureed or mashed", "raw": "raw", "sliced": "sliced", "whipped": "whipped"}
TEMPLATES = ["a photo of {} food.", "a close-up photo of {} food.", "a photo of food that is {}.",
             "a cooking photo of something {}."]

d = np.load("features/clip_vitb32.npz"); te = d["split"] == "test"
X = torch.tensor(d["X"][te]); X = X / X.norm(dim=1, keepdim=True); y = d["y"][te]
m = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").eval(); tok = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
labels = sorted(NAMES); W = []
with torch.no_grad():
    for l in labels:
        t = m.get_text_features(**tok([tp.format(NAMES[l]) for tp in TEMPLATES], padding=True, return_tensors="pt"))
        if not torch.is_tensor(t): t = t.pooler_output
        t = t / t.norm(dim=1, keepdim=True); t = t.mean(0); W.append(t / t.norm())
W = torch.stack(W); pred = np.array(labels)[(X @ W.T).argmax(1).numpy()]
res = {"test_n": int(te.sum()), "test_acc": float(accuracy_score(y, pred)),
       "test_macro_f1": float(f1_score(y, pred, average="macro")), "templates": TEMPLATES, "class_names": NAMES}
json.dump(res, open("results/clip_zero_shot.json", "w"), indent=1); print(res["test_acc"], res["test_macro_f1"])
