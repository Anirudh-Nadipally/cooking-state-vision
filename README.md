# Cooking-state recognition with frozen vision foundation models

A small, fully measured study of **recognising the state of food** (raw, sliced, diced, browned, burnt, ...) from images, plus a video track, built as a learning project for a countertop-cooking-robot use case. Everything here ran on a **2-vCPU ARM CPU sandbox (Neoverse-V2, no GPU)**, so I used frozen backbones and light probes; a full fine-tune and a larger video run are scripted for a free T4 but **have not been run yet**.

Every number in this README comes from a file in `results/`, produced by the scripts in `src/`. If something did not run, it says so.

## TL;DR (measured)

| What | Result |
|---|---|
| Task | 12-way food-state classification, 5,282 images (MIT-States cooking subset), stratified 70/15/15 split |
| DINOv2 ViT-S/14, frozen + linear probe | **49.6% test accuracy** (95% CI 46.4-52.9), macro-F1 **0.479**, n_test = 802 (majority-class baseline: 13.5%) |
| CLIP ViT-B/32, frozen + linear probe | 47.8% acc, macro-F1 0.464. Not significantly different from DINOv2 (paired diff +1.9 pts, CI -2.0 to +5.5, McNemar p = 0.34) |
| ResNet-50 (ImageNet-1k), frozen + linear probe | 39.3% acc, macro-F1 0.374. DINOv2 is +10.3 pts (CI +6.4 to +14.2, McNemar p = 1.1e-7) |
| CLIP ViT-B/32 zero-shot (no training) | 32.8% acc, macro-F1 0.306 |
| ONNX export (DINOv2-S + head), batch 1, 2 threads | PyTorch fp32 114 ms; ONNX Runtime fp32 129 ms; **ORT dynamic int8 69 ms**, 24 MB, test acc 48.9% (vs 49.6% fp32) |
| Temporal smoothing (5 synthetic videos built from test images) | EMA cuts state flips from 47.8 to 27.4 per video (true: 11), with no reliable accuracy gain (42.6% to 43.2%, std about 10 pts) |
| Video track (EPIC-KITCHENS-100, 5 cooking actions, 90 test clips from unseen kitchens) | **V-JEPA 2 ViT-L frozen + attentive probe: 61.8% +- 4.6** (macro-F1 0.613) vs best DINOv2 per-frame + pooling 50.0%; chance 20%. [Details](#video-track-v-jepa-2-vs-dinov2--temporal-pooling) |

**The main lesson is about the labels, not the model.** In a quick single-rater check of 48 random test images, 11 labels were not supported by the image and 8 were ambiguous (details below). With labels like that, roughly 50% accuracy says more about the dataset than about DINOv2.

---

## 1. Problem

A cooking robot must know *what state the food is in* to decide what to do next: is the onion diced yet, has the garlic browned, is something about to burn. This project asks a narrow version of that: **given one image (or a short clip), which preparation/cooking state is the food in?** It also asks how far frozen, general-purpose vision foundation models get without any task-specific fine-tuning, and what it costs to run them on a CPU.

## 2. Data

### Image track: MIT-States cooking subset (used)

- **What I planned:** the Cooking State Recognition Challenge dataset (Jelodar & Sun, USF RPAL: whole, sliced, diced, julienne, grated, peeled, ...).
- **Why I didn't use it:** the public Box links on the [RPAL page](https://www.usf.edu/ai-cybersecurity-computing/labs/rpal/datasets/cooking.aspx) only serve *sample* zips (133 and 141 images). The only full copy I found was a third-party Google Drive mirror with no stated license, and it wouldn't download (permission error). I didn't use unofficial copies.
- **What I used instead:** **MIT-States** (Isola, Lim, Adelson, *Discovering States and Transformations in Image Collections*, CVPR 2015; [project page](https://web.mit.edu/phillipi/Public/states_and_transformations/index.html)). It has 63k web images of 245 nouns in 115 adjective-states. The project page gives no explicit license, and the images were crawled from the web, so treat it as **research use only**. The official download link is dead, so I fetched the same release from a public Hugging Face mirror: [`AaronWu901225/MIT_states_UT_zappos`](https://huggingface.co/datasets/AaronWu901225/MIT_states_UT_zappos) (`dataset.zip`, `mitstates/images/<adj>_<noun>/`).
- **Subset** (`src/prepare_data.py`): 40 food nouns (apple, beef, bread, cheese, chicken, eggs, potato, tomato, ...) x 13 cooking adjectives, mapped to **12 classes** (`pureed` and `mashed` merged). Exact-duplicate files were removed by MD5 (1 removed). The split is a stratified 70/15/15 by class with seed 0 (train 3,694 / val 786 / test 802). The split file is committed as `results/splits.csv`.

| class | train | val | test |
|---|---|---|---|
| browned | 280 | 60 | 60 |
| burnt | 160 | 34 | 35 |
| caramelized | 501 | 107 | 108 |
| cooked | 305 | 65 | 67 |
| crushed | 209 | 44 | 46 |
| diced | 395 | 84 | 86 |
| melted | 128 | 27 | 28 |
| peeled | 268 | 57 | 58 |
| pureed_mashed | 498 | 106 | 108 |
| raw | 298 | 63 | 65 |
| sliced | 498 | 106 | 108 |
| whipped | 154 | 33 | 33 |

**Known caveat (measured, informally):** MIT-States labels come from search queries ("browned butter", "burnt sugar cake"), so many images name a state that is not visible. In a single-rater visual check of 48 random test images (`results/label_audit_seed123.csv`, grid in `results/figures/label_audit_seed123.png`), **11/48 labels were not supported by the image** (for example "browned butter" on a plain cake slice, or "caramelized fruit" on a fresh fruit bowl), and **8/48 were ambiguous**. This was one quick pass by one rater, not a proper annotation study, but it means the accuracy ceiling here is well below 100%. The split is by image, not by noun or source site, so near-duplicates from the same web page could still sit across splits. I didn't check for that beyond exact MD5 matches.

### Video track: EPIC-KITCHENS-100 clips

See [Video track](#video-track-v-jepa-2-vs-dinov2--temporal-pooling).

## 3. Method

1. **Frozen features** (`src/extract_features.py`): resize to 256 (bicubic), center-crop 224, then normalise.
   - DINOv2 ViT-S/14 (`facebook/dinov2-small`, 22M params): final CLS token, 384-d.
   - CLIP ViT-B/32 (`openai/clip-vit-base-patch32`, vision tower 88M): projected image embedding, 512-d.
   - ResNet-50 (torchvision `IMAGENET1K_V2`): global-average-pooled, 2048-d.
2. **Linear probe** (`src/linear_probe.py`): standardise on train, then multinomial logistic regression. C is chosen on **val** from {3e-4 ... 1}, the model is fit on train, and **test is evaluated once**. 95% CIs come from 1,000 bootstrap resamples of the test set. Backbones are compared with a **paired** bootstrap and an exact McNemar test on the same 802 images (`src/report.py`).
3. **Deployable head:** the scaler is folded into the linear layer (W' = W/sigma, b' = b - W' mu), so inference is `backbone -> one nn.Linear` (`src/model.py`, `results/head_dinov2_vits14.pt`).
4. **CLIP zero-shot** (`src/clip_zero_shot.py`): 4 prompt templates per class, averaged text embeddings, cosine similarity. It uses no training images.
5. **Fine-tune option** (`src/finetune.py`): 1 epoch training only the head, then the full network with layer-wise lr decay (0.75), AdamW + cosine, RandomResizedCrop/flip/colour-jitter, label smoothing 0.1, and AMP. The model is picked on val and test is evaluated once. **Not run at full scale** (GPU needed); see section 7.

## 4. Results: image track

All rows use the same held-out test split (n = 802). Majority-class baseline: 108/802 = 13.5%. Chance (12 classes): 8.3%.

| backbone (frozen) | params | feat dim | best C (val) | val acc | **test acc [95% CI]** | **test macro-F1 [95% CI]** |
|---|---|---|---|---|---|---|
| **DINOv2 ViT-S/14** | 22M | 384 | 0.003 | 0.458 | **0.496 [0.464, 0.529]** | **0.479 [0.439, 0.515]** |
| CLIP ViT-B/32 (image tower) | 88M | 512 | 0.03 | 0.476 | 0.478 [0.443, 0.510] | 0.464 [0.424, 0.500] |
| ResNet-50 ImageNet-1k | 25M | 2048 | 0.001 | 0.385 | 0.393 [0.362, 0.428] | 0.374 [0.336, 0.411] |
| CLIP ViT-B/32 zero-shot | 88M (+text) | - | - | - | 0.328 | 0.306 |

Paired comparisons on the same test images:

| comparison | acc diff [95% paired CI] | A right / B wrong | A wrong / B right | McNemar p |
|---|---|---|---|---|
| DINOv2 vs CLIP B/32 | +0.019 [-0.020, +0.055] | 115 | 100 | 0.34 (no significant difference) |
| DINOv2 vs ResNet-50 | +0.103 [+0.064, +0.142] | 163 | 80 | 1.1e-7 |

How to read this:
- **The self-supervised ViT (DINOv2-S) and the language-supervised ViT (CLIP B/32) are tied on this data, and both beat the supervised ImageNet CNN by about 9-10 points.** DINOv2-S does it with a quarter of CLIP's vision parameters.
- **A linear probe on 3.7k labelled images beats CLIP zero-shot by about 15 points.** Even a small amount of task-specific labelling is worth far more than prompt engineering for fine-grained states.
- On val, CLIP is slightly ahead (0.476 vs 0.458). On test, DINOv2 is slightly ahead. That is the noise level the CIs describe.

**Per-class (DINOv2, test)**: `results/image_probe_summary.md`. Confusion matrix: `results/figures/confusion_dinov2_vits14.png`.

| class | P | R | F1 | n |
|---|---|---|---|---|
| peeled | 0.712 | 0.638 | **0.673** | 58 |
| raw | 0.564 | 0.677 | 0.615 | 65 |
| sliced | 0.523 | 0.620 | 0.568 | 108 |
| burnt | 0.607 | 0.486 | 0.540 | 35 |
| pureed_mashed | 0.457 | 0.546 | 0.498 | 108 |
| caramelized | 0.453 | 0.537 | 0.492 | 108 |
| diced | 0.457 | 0.430 | 0.443 | 86 |
| cooked | 0.426 | 0.388 | 0.406 | 67 |
| melted | 0.529 | 0.321 | 0.400 | 28 |
| whipped | 0.414 | 0.364 | 0.387 | 33 |
| crushed | 0.452 | 0.304 | 0.364 | 46 |
| browned | 0.450 | 0.300 | **0.360** | 60 |

**Failure analysis** (`results/figures/failures_dinov2_vits14.png` shows the 24 most confident mistakes):
- **The states aren't mutually exclusive.** A halved pear labelled `peeled` is predicted `sliced`. Ham labelled `sliced` is predicted `raw`. Both answers are visibly true. A single-label softmax is the wrong output for this; it should be **multi-label** (cut geometry x doneness x texture).
- **Doneness is a continuum.** The top confusions are caramelized <-> cooked/browned and cooked -> raw (10/67). `browned` has the lowest F1 (0.36).
- **Texture states blur together:** diced -> pureed_mashed (11/86), crushed -> pureed_mashed (9/46), crushed -> caramelized (10/46).
- **Some "errors" are label noise.** For example, `peeled (banana)` shows whole unpeeled bananas, and `burnt (pizza)` is predicted `sliced` on what is a sliced pizza with a charred edge.

## 5. Edge / on-robot angle: ONNX + CPU latency

`src/export_onnx.py` exports DINOv2-S/14 plus the folded linear head as a single ONNX graph (opset 17, dynamic batch), and also a dynamically quantised int8 version (weights only, via `onnxruntime.quantization`). Latency is for batch 1, 224x224, 2 threads on the sandbox's 2-vCPU ARM Neoverse-V2: median of 50 runs after 5 warm-up runs, model only (no JPEG decode). Full output: `results/onnx_latency.json`.

| runtime | median ms | p90 ms | file size | test acc (n = 802) |
|---|---|---|---|---|
| PyTorch eager fp32 | 114.4 | 118.4 | - | 0.496 |
| ONNX Runtime fp32 | 128.9 | 139.7 | 88.5 MB | 0.496 (max abs logit diff vs PyTorch 4.8e-6) |
| **ONNX Runtime int8 (dynamic)** | **68.7** | 71.6 | **24.3 MB** | 0.489 (89.5% of predictions agree with fp32) |

So int8 gives 1.9x lower latency than ORT fp32 and a 3.6x smaller file, at a cost of -0.7 points accuracy. The 10.5% of predictions that flip are a reminder to re-check per-class behaviour before shipping a quantised model. Static quantisation with a calibration set, a smaller input size, or a GPU/NPU runtime (TensorRT on a Jetson-class board) are the obvious next measurements. **I haven't measured any of these.**

End-to-end `src/infer.py` on a real 15 s video at 2 fps: 154 ms/frame with PyTorch fp32 and 129 ms/frame with ONNX int8, including OpenCV decode and preprocessing.

## 6. Video inference and temporal smoothing

`src/infer.py --video file.mp4` samples frames with OpenCV at `--fps`, classifies each frame, then reports three causal smoothers (`src/smoothing.py`):
- **EMA** of class probabilities (alpha = weight of the newest frame)
- **majority vote** over the last w frames
- **EMA + hysteresis**: the reported state only changes after the new state has held for k frames. This is what a controller wants, because a spurious "burnt!" for one frame shouldn't trigger an action.

**Quantitative check (synthetic, clearly labelled):** I have no public video with frame-level labels for these states, so `src/make_synthetic_video.py` builds videos **from held-out test images only**. Each video has 3 cooking progressions (e.g. raw -> sliced -> diced -> cooked -> browned -> burnt), with 3 images per state and each image held for 4 frames. Every frame gets an independent random crop, brightness/contrast change, blur, and noise. That gives 144 frames per video and 11 true state changes. I ran 5 seeds (`results/video_smoothing_summary.json`):

| method | frame accuracy (mean +- std, 5 videos) | state switches per video (true = 11) |
|---|---|---|
| raw per-frame | 0.426 +- 0.084 | 47.8 +- 3.4 |
| EMA alpha=0.3 | 0.432 +- 0.114 | 27.4 +- 4.5 |
| EMA alpha=0.5 | 0.442 +- 0.097 | 33.0 +- 3.3 |
| majority w=5 | 0.383 +- 0.089 | 30.4 +- 3.0 |
| EMA alpha=0.3 + hysteresis k=3 | 0.343 +- 0.125 | 18.6 +- 3.3 |
| EMA alpha=0.5 + hysteresis k=2 | 0.410 +- 0.113 | 24.4 +- 2.4 |

The honest reading: **smoothing roughly halves the flicker, but it doesn't make the model more accurate.** The per-frame errors are mostly *systematic*. The same image is wrong across all its jittered frames, so there's no independent noise to average away. Stronger smoothing (hysteresis) also adds lag at true transitions, which costs accuracy. Temporal post-processing can't fix a weak per-frame model. It can only trade responsiveness for stability. That's the argument for temporal *models* (section 8 and the video track) rather than temporal *filters*.

**Qualitative real-video demo:** `results/demo_pexels_grilled_vegetables_preds.csv` uses a 15 s Pexels clip of vegetables on a grill pan, from the [`MongoDB/cooking-videos-with-captions`](https://huggingface.co/datasets/MongoDB/cooking-videos-with-captions) dataset (CC BY 3.0 per the dataset card, videos from pexels.com). It predicts `sliced` for the first frame, then `caramelized` for 30 of the remaining 31 frames. Confidence is low, 0.18-0.47. The AI-generated caption mentions char marks and caramelising, so the prediction is plausible, but this clip has **no ground truth**, and I make no accuracy claim from it. Raw predictions switched 3 times; every smoother switched once.

## Video track: V-JEPA 2 vs DINOv2 + temporal pooling

Frozen features + probes on 300 EPIC-KITCHENS-100 clips (5 actions: cut, stir_mix, pour, wash, scoop; 210 train / 90 test, split by participant so test kitchens are unseen; chance = 20%). Same clips, 16 frames each, CPU only.

| features (frozen) | probe | test acc | test macro-F1 |
|---|---|---|---|
| V-JEPA 2 ViT-L (16 frames, 256px) | attentive probe (5 seeds) | 0.618 +- 0.046 | 0.613 +- 0.045 |
| V-JEPA 2 ViT-L (16 frames, 256px) | linear, mean-pooled tokens | 0.567 | 0.561 |
| DINOv2 ViT-S/14 per frame | linear, mean-pooled | 0.500 | 0.498 |
| DINOv2 ViT-S/14 per frame | linear, [mean, std] over time | 0.478 | 0.473 |
| DINOv2 ViT-S/14 per frame | attentive probe (5 seeds) | 0.460 +- 0.044 | 0.456 +- 0.041 |

Reading: the video-native self-supervised model (V-JEPA 2) beats per-frame image features plus temporal pooling by about 12 points on unseen kitchens, which suggests motion matters for cooking actions. Caveats: only 90 test clips, so intervals are wide; V-JEPA 2 ViT-L is about 9x slower per clip than DINOv2-S on this CPU (14.7 s vs 1.7 s for 16 frames), so on-robot use would need a GPU/NPU, a smaller variant, or distillation. Full numbers: `results/video_probe_summary.md`, `results/video_probe.json`, confusion matrix `results/figures/confusion_video_probe.png`.

## 7. What did not run (yet)

- **Full fine-tune of DINOv2-S** (`src/finetune.py`, notebook section 3): not run, because there's no GPU here. I only ran a CPU *smoke test* on a tiny subset to prove the code runs end-to-end (`results/finetune_smoke.json`: 96 train / 48 val / 48 test images, 2 epochs, batch 16, on a shared CPU. The head was initialised from the linear probe and scored 35.4% on the 48 smoke-val images *before* any training. That confirms the probe head loads correctly into the fine-tune model, since a broken load would sit near chance. Each epoch over 96 images took about 100 s on a contended CPU, which is why the real run needs a GPU). Its numbers are meaningless as accuracy and are not reported as results.
- **Larger V-JEPA 2 run** (200 clips/class): scripted in `notebooks/kaggle_t4_full_run.ipynb`, section 4, **not run**.
- **DINOv2 CLS + mean-patch-token features** (the standard DINOv2 linear-eval protocol), **larger backbones** (ViT-B/L), **CLIP ViT-L/14**: not run, for CPU time.
- **TensorRT / Jetson latency**: not measured.

## 8. How I'd approach Posha's cooking-vision problem

*A one-page plan grounded in what the measurements above showed. These are my working hypotheses, not claims about Posha's system, which I haven't seen.*

**1. The label space is the product.** The biggest measured failure here wasn't the backbone. It was a single-label taxonomy over states that co-occur (sliced *and* raw) and labels that describe the recipe rather than the pixels. For a robot I'd define labels by **what the controller acts on**, factored into independent heads:
- cut geometry: whole / halved / sliced / diced / minced / grated
- doneness: an *ordinal* scale per ingredient (raw -> translucent -> golden -> brown -> dark -> burnt), trained with an ordinal or regression loss, not as unrelated classes
- texture/phase: solid / softened / melted / pureed / liquid reduced
- events: added, stirred, boiling, smoking, spill

Doneness labels should be **anchored to time and temperature logs** from the robot itself (pan temperature, seconds since ingredient-in). Those are cheap, consistent weak labels, and they're far better than web search terms.

**2. Data: in-domain beats more web data.** A fixed camera over a known pan, with controlled lighting, is a *much easier* distribution than MIT-States' web photos. Every cooking run is also free unlabelled video. So the plan would be:
- (a) Log every run (frames, sensor data, recipe step).
- (b) Use the measured fact that frozen SSL features + a linear head get a usable baseline from a few thousand labels (DINOv2-S: 49.6% on 12 noisy web classes, with no fine-tuning) to stand up a model in days.
- (c) Label actively: send the frames where the model is least confident, or where it disagrees with the recipe timeline, to a human.
- (d) Continue **self-supervised pretraining on in-domain video** (DINOv2/V-JEPA-style objectives) before fine-tuning.
- (e) Hold out *by session and by dish*, never by frame, because adjacent frames leak.

**3. Temporal models, not temporal filters.** My smoothing experiment showed that EMA/majority/hysteresis roughly halves flicker but doesn't add accuracy when errors are systematic. Real gains should come from models that see *change*:
- (i) Clip-level video encoders (V-JEPA 2-style) with an attentive probe for actions and events
- (ii) Per-frame foundation features + a small causal temporal head (GRU or temporal transformer over DINOv2 tokens), trained to predict state and **time-to-next-state** ("about 40 s to golden"). Time-to-next-state is what a controller actually needs.
- (iii) **Change detection against the step's start frame**: the difference in embedding space since the ingredient went in is a strong doneness signal that a single frame lacks.

Hysteresis stays, but only as the last-mile safety layer.

**4. On-robot constraints.** I measured DINOv2-S + head at **69 ms per frame on 2 ARM CPU threads with int8 ONNX** (49.6% -> 48.9% accuracy). Cooking states change over seconds, so 1-2 Hz is enough for state, and that budget fits even on a CPU. A Jetson-class GPU with TensorRT fp16 would leave headroom for a temporal head and a second camera. The design choices that matter:
- one shared frozen or lightly tuned backbone feeding several cheap heads, so adding a task costs no extra backbone compute
- a fixed input crop on the pan region of interest
- steam and condensation on the lens, oil splatter, and lighting from the induction display treated as first-class augmentations and test conditions
- per-class re-validation after quantisation (10.5% of int8 predictions flipped here)
- no internet dependency

**5. Failure modes to design for:**
- Steam and smoke occluding the pan.
- Lens fogging or splatter. Detect it as its own class and ask for cleaning, rather than predicting a cooking state.
- Specular glare on oil.
- Ingredient-specific colour priors: turmeric looks "browned"; red chilli oil looks "burnt".
- Mixed pans, where different ingredients are in different states. This needs region-level or segmentation-based state, not one label per image.
- The label gap between "what the recipe says" and "what is visible". This is the same failure the label audit found here.
- Distribution shift from new cookware or new kitchens.
- **Asymmetric costs**: missing "burnt" is far worse than a false "browned". So the burnt and smoke detectors need their own high-recall operating point, set on a validation curve, and the controller should take a conservative action (lower heat) when unsure.

## Reproduce

```bash
pip install -r requirements.txt
# image track (CPU: about 13 + 7 + 8 min of feature extraction on 2 ARM vCPUs)
curl -L -o /tmp/mit.zip https://huggingface.co/datasets/AaronWu901225/MIT_states_UT_zappos/resolve/main/dataset.zip
python src/prepare_data.py --zip /tmp/mit.zip --out data
for b in dinov2_vits14 clip_vitb32 resnet50_in1k; do python src/extract_features.py --backbone $b; python src/linear_probe.py --backbone $b; done
python src/clip_zero_shot.py && python src/report.py
python src/export_onnx.py
# inference
python src/infer.py --image some.jpg
python src/infer.py --video some.mp4 --fps 2 --out_csv preds.csv --out_video annotated.mp4 [--onnx results/cooking_state_dinov2_vits14_int8.onnx]
# synthetic smoothing eval
for s in 0 1 2 3 4; do python src/make_synthetic_video.py --seed $s --out results/synth/synthetic_seed$s.mp4; python src/eval_video_smoothing.py --video results/synth/synthetic_seed$s.mp4; done; python src/aggregate_synth.py
# GPU: notebooks/kaggle_t4_full_run.ipynb
```

Timing note: the per-image extraction times in `results/linear_probe_*.json` include JPEG decode from a network filesystem, and DINOv2 ran first with a cold cache. **Don't compare backbones on those numbers.** Use the latency benchmark in section 5.

## Layout

```
src/prepare_data.py           MIT-States cooking subset + split
src/extract_features.py       frozen DINOv2 / CLIP / ResNet-50 features
src/linear_probe.py           val-tuned logistic-regression probe, bootstrap CIs, folded head
src/clip_zero_shot.py         CLIP zero-shot baseline
src/report.py                 tables, paired tests, confusion matrices, failure grid
src/audit_grid.py             random test-image grid for the label audit
src/model.py, src/infer.py    deployable model; image + video inference (OpenCV)
src/smoothing.py              EMA / majority / hysteresis
src/make_synthetic_video.py, src/eval_video_smoothing.py, src/aggregate_synth.py
src/export_onnx.py            ONNX fp32 + int8 export, latency, parity
src/finetune.py               full fine-tune (GPU)
src/prepare_epic_clips.py, src/extract_video_features.py, src/video_probe.py   video track
notebooks/kaggle_t4_full_run.ipynb
results/                      every number in this README (json/csv/md) + figures
```

Large artifacts (images, clips, features, ONNX files, videos) are git-ignored and regenerated by the scripts.

## Licenses and credits

- MIT-States: Isola, Lim, Adelson, CVPR 2015. No explicit license is stated, and the images are web-crawled, so it's for research use. Accessed via the HF mirror above.
- EPIC-KITCHENS-100: Damen et al., IJCV 2022 / TPAMI 2021, **CC BY-NC 4.0** (non-commercial). Clips via `lightly-ai/epic-kitchens-100-clips`.
- Pexels demo clip via `MongoDB/cooking-videos-with-captions` (CC BY 3.0 per the card).
- Models: DINOv2 (Apache-2.0), CLIP (MIT), V-JEPA 2 (Meta, see the model card), torchvision ResNet-50 (BSD).
