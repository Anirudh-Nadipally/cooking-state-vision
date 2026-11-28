"""Evaluate an image-detail check at matched clean-validation coverage, or inspect one photo."""
import argparse
import csv
import gzip
import json
from collections import defaultdict
import math
from pathlib import Path
from statistics import median

import numpy as np
from visibility_gate import CONDITIONS, MODELS, transform


def detail_index(normalized):
    """Mean absolute luminance Laplacian / standard deviation on ImageNet-normalized NCHW crops."""
    from finetune import IMAGENET
    rgb = normalized.new_tensor(IMAGENET[1]).view(1,3,1,1) * normalized
    rgb = rgb + normalized.new_tensor(IMAGENET[0]).view(1,3,1,1)
    lum = (rgb * normalized.new_tensor([0.2126, 0.7152, 0.0722]).view(1,3,1,1)).sum(1)
    lap = (4*lum[:,1:-1,1:-1] - lum[:,1:-1,:-2] - lum[:,1:-1,2:]
           - lum[:,:-2,1:-1] - lum[:,2:,1:-1])
    return lap.abs().mean((1,2)) / lum.std((1,2), unbiased=False).clamp_min(1e-6)


def record_detail(destination):
    import torch
    from torch.utils.data import DataLoader
    from finetune import DS, EVAL_TF

    with open("data/splits.csv", newline="") as stream:
        manifest = list(csv.DictReader(stream))
    labels = sorted({r["label"] for r in manifest})
    torch.set_num_threads(2)
    tmp = destination.with_suffix(".tmp")
    with gzip.open(tmp, "wt", newline="") as out, torch.inference_mode():
        writer = csv.writer(out)
        writer.writerow(["path", "split", "condition", "detail"])
        for split in ("val", "test"):
            rows = [r for r in manifest if r["split"] == split]
            loader = DataLoader(DS(rows, labels, EVAL_TF, "data"), batch_size=32, num_workers=2)
            offset = 0
            for x, _ in loader:
                paths = [r["path"] for r in rows[offset:offset+len(x)]]
                for condition in (("clean",) if split == "val" else CONDITIONS):
                    scores = detail_index(transform(x, condition)).tolist()
                    writer.writerows((p,split,condition,s) for p,s in zip(paths,scores))
                offset += len(x)
    tmp.replace(destination)


def decision(confidence, detail, score_min, detail_min):
    if detail < detail_min:
        return "defer_low_detail"
    if confidence < score_min:
        return "defer_low_confidence"
    return "accept"


def replay(root):
    with gzip.open(root/"image_detail.csv.gz", "rt", newline="") as stream:
        detail = {}
        for row in csv.DictReader(stream):
            key = (row["split"], row["condition"], row["path"])
            value = float(row["detail"])
            if key in detail or not math.isfinite(value) or value < 0:
                raise ValueError(f"Duplicate row or invalid image detail for {key}")
            detail[key] = value
    source = root/"visibility_scores.csv"
    if source.exists():
        stream = source.open(newline="")
    else:
        stream = gzip.open(source.with_suffix(".csv.gz"), "rt", newline="")
    by_group = defaultdict(list)
    visited = {model: set() for model in MODELS}
    with stream:
        for row in csv.DictReader(stream):
            split, cond, path = row["split"], row["condition"], row["path"]
            key = (split, cond, path)
            model = row["model"]
            confidence = float(row["confidence"])
            if key in visited[model] or key not in detail or not 0 <= confidence <= 1:
                raise ValueError(f"Invalid or unpaired prediction for {model}/{key}")
            visited[model].add(key)
            by_group[model,split,cond].append((confidence,detail[key],row["pred"]==row["label"]))
    if any(keys != detail.keys() for keys in visited.values()):
        raise ValueError("The image-detail and prediction files must cover identical examples.")
    min_detail = float(np.quantile([v for (s,c,_),v in detail.items() if (s,c)==("val","clean")], 0.05))
    result = {"detail_min": min_detail, "quality_quantile": 0.05, "models": {}}
    for model in MODELS:
        val = by_group[model,"val","clean"]
        score_min = median(v[0] for v in val)
        joint_count = sum(decision(conf,d,score_min,min_detail)=="accept" for conf,d,_ in val)
        if joint_count == 0:
            raise ValueError("No validation examples passed the joint gate.")
        match_min = sorted((v[0] for v in val),reverse=True)[joint_count-1]
        conditions = {}
        for condition in CONDITIONS:
            rows = by_group[model,"test",condition]
            counts = {}
            for name,conf_limit,detail_limit in (("matched_confidence",match_min,-np.inf),
                                                 ("confidence_and_detail",score_min,min_detail)):
                kept = [correct for conf,d,correct in rows if decision(conf,d,conf_limit,detail_limit)=="accept"]
                counts[name] = {"total":len(rows),"correct_accepted":sum(kept),"wrong_accepted":len(kept)-sum(kept),
                                "deferred":len(rows)-len(kept)}
            conditions[condition] = counts
        result["models"][model] = {"confidence_min":score_min,"matched_confidence_min":match_min,
                                   "joint_validation_accepted":joint_count,
                                   "matched_validation_accepted":sum(conf>=match_min for conf,_,_ in val),
                                   "validation_total":len(val),"conditions":conditions}
    return result


def inspect(path, root):
    import torch
    from PIL import Image
    from model import PREPROCESS, CookingStateModel

    with Image.open(path) as image:
        x = PREPROCESS(image.convert("RGB")).unsqueeze(0)
    net = CookingStateModel(str(root/"head_dinov2_vits14.pt")).eval()
    policy = json.loads((root/"detail_gate.json").read_text())
    with torch.inference_mode():
        conf, idx = net(x).softmax(1).max(1)
        quality = detail_index(x).item()
    label = net.labels[idx.item()]
    action = decision(conf.item(), quality, policy["models"]["frozen"]["confidence_min"], policy["detail_min"])
    return {"decision":action,"accepted_label":label if action=="accept" else None,
            "top_candidate":label,"confidence":conf.item(),"detail":quality}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--record", action="store_true", help="Compute image-detail indices from the prepared dataset.")
    mode.add_argument("--image", type=Path, help="Inspect one photo with the frozen model and saved thresholds.")
    parser.add_argument("--results-dir",type=Path,default=Path("results"))
    args = parser.parse_args()
    if args.image:
        print(json.dumps(inspect(args.image,args.results_dir),indent=2))
        return
    if args.record:
        record_detail(args.results_dir/"image_detail.csv.gz")
    report = replay(args.results_dir)
    encoded = json.dumps(report,indent=2,allow_nan=False)
    (args.results_dir/"detail_gate.json").write_text(encoded+"\n")
    print(encoded)


if __name__ == "__main__":
    main()
