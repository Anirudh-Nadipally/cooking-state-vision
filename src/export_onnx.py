"""Export DINOv2-S/14 + linear head to ONNX and measure CPU latency (batch 1, 224x224).

Compares PyTorch eager vs ONNX Runtime (fp32), and ONNX Runtime with dynamic int8
weight quantisation, on this machine's CPU. Also checks output parity and int8
agreement on the real held-out test images.
"""
import os, sys, time, json, csv
import numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from model import CookingStateModel, PREPROCESS
from PIL import Image

def bench(fn, x, warm=5, n=50):
    for _ in range(warm): fn(x)
    ts = []
    for _ in range(n):
        t = time.perf_counter(); fn(x); ts.append((time.perf_counter() - t) * 1000)
    return {"median_ms": float(np.median(ts)), "p90_ms": float(np.percentile(ts, 90)), "n": n}

def main():
    torch.set_num_threads(os.cpu_count())
    m = CookingStateModel().eval()
    x = torch.randn(1, 3, 224, 224)
    out = "results/cooking_state_dinov2_vits14.onnx"
    torch.onnx.export(m, (x,), out, input_names=["pixel_values"], output_names=["logits"],
                      dynamic_axes={"pixel_values": {0: "batch"}, "logits": {0: "batch"}},
                      opset_version=17, dynamo=False)
    import onnxruntime as ort
    from onnxruntime.quantization import quantize_dynamic, QuantType
    q = out.replace(".onnx", "_int8.onnx")
    quantize_dynamic(out, q, weight_type=QuantType.QInt8)
    so = ort.SessionOptions(); so.intra_op_num_threads = os.cpu_count()
    s32 = ort.InferenceSession(out, so, providers=["CPUExecutionProvider"])
    s8 = ort.InferenceSession(q, so, providers=["CPUExecutionProvider"])
    xn = x.numpy()
    with torch.inference_mode(): ref = m(x).numpy()
    res = {"cpu": os.popen("lscpu | grep 'Model name' | sed 's/.*: *//'").read().strip(), "threads": os.cpu_count(),
           "onnx_mb": os.path.getsize(out) / 1e6, "onnx_int8_mb": os.path.getsize(q) / 1e6,
           "max_abs_logit_diff_fp32": float(np.abs(s32.run(None, {"pixel_values": xn})[0] - ref).max())}
    with torch.inference_mode():
        res["pytorch_fp32"] = bench(lambda z: m(z), x)
    res["onnxruntime_fp32"] = bench(lambda z: s32.run(None, {"pixel_values": z}), xn)
    res["onnxruntime_int8_dynamic"] = bench(lambda z: s8.run(None, {"pixel_values": z}), xn)
    # accuracy of fp32 ONNX vs int8 ONNX on the real test split
    rows = [r for r in csv.DictReader(open("data/splits.csv")) if r["split"] == "test"]
    labels = m.labels; c32 = c8 = agree = 0
    for i in range(0, len(rows), 32):
        b = rows[i:i + 32]
        ims = []
        for r in b:
            im = Image.open(os.path.join("data", r["path"])); im.draft("RGB", (448, 448)); ims.append(PREPROCESS(im.convert("RGB")))
        z = torch.stack(ims).numpy()
        p32 = s32.run(None, {"pixel_values": z})[0].argmax(1); p8 = s8.run(None, {"pixel_values": z})[0].argmax(1)
        for r, a_, b_ in zip(b, p32, p8):
            c32 += labels[a_] == r["label"]; c8 += labels[b_] == r["label"]; agree += a_ == b_
    n = len(rows)
    res.update({"test_n": n, "test_acc_onnx_fp32": c32 / n, "test_acc_onnx_int8": c8 / n, "int8_fp32_agreement": agree / n})
    json.dump(res, open("results/onnx_latency.json", "w"), indent=1)
    print(json.dumps(res, indent=1))

if __name__ == "__main__":
    main()
