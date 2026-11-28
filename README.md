# Cooking-State Vision

Can a cooking robot use a camera to decide when a recipe step is complete? This project tests three parts of that problem: recognizing 12 food states in still images, identifying five cooking actions in video, and running the image classifier on an ARM CPU. The benchmark images are web photos, and the action clips come from head-mounted cameras. Neither dataset measures when to advance a recipe in an overhead pan view.

## Can the model tell when the camera loses detail?

I set each model's confidence threshold on **786 clean validation images**, then kept it fixed across **802 paired test images**. On the fine-tuned model, confidence alone accepted **130 wrong predictions** on the originals and **142** when the same images were dimmed and reduced to 28×28 detail. In 37 cases an accepted, correct prediction became an accepted mistake.

I added a contrast-normalized image-detail check and compared it against a stricter confidence-only rule. Both accepted **372 of 786 clean validation images**. On the dimmed, 28×28 test frames the stricter confidence-only rule kept 83 correct and 130 wrong predictions. The combined rule deferred all 802. With original images, it kept 261 correct and 125 wrong predictions, versus 268 and 122 for confidence alone.

With the same thresholds, the combined rule answered only 28 of 802 images under 15-pixel horizontal blur. Of those, **11 were correct and 17 were wrong**. That makes the detail check worth testing as a signal to capture another frame. Its passing result provides little reassurance under this kind of blur.

![Paired correct, wrong and deferred predictions under fixed validation thresholds](results/figures/visibility_gate.png)

[Method, transfer tests and single-photo command](docs/visibility-gate.md) · [Per-image model scores](results/visibility_scores.csv.gz) · [Image-detail measurements](results/image_detail.csv.gz)

## What changed after fine-tuning?

I initialized DINOv2-S/14 from a fitted linear head and fine-tuned all layers for 15 epochs on a Tesla T4. The split manifest matched the frozen run byte for byte. Validation accuracy improved, but the selected checkpoint classified only one more image correctly in the training script’s test evaluation. Ranking images by model confidence gave a larger observed difference.

| Measure | Frozen DINOv2 | Fine-tuned DINOv2 |
|---|---:|---:|
| Validation accuracy, 786 images | 45.80% | 50.25% |
| Full test accuracy, 802 images, training evaluation for fine-tune | 398/802 (49.63%) | 399/802 (49.75%) |
| Full test macro-F1, same evaluations | 0.479 | 0.489 |
| Most confident 401 images per model, prediction CSVs | 260/401 (64.84%) | 275/401 (68.58%) |
| Most confident 200 images per model, prediction CSVs | 154/200 (77.00%) | 158/200 (79.00%) |

The top-half sets share 280 images. The 3.74 percentage-point difference describes two policies that each answer half the test set. A paired image bootstrap that resampled both models together and recomputed the cutoff in each of 5,000 resamples gave a 95% interval of **−0.50 to +8.23 points**. This interval describes image-sampling uncertainty on this split. Variation between training seeds or kitchens would require additional runs.

**Why two full-test counts appear.** The training evaluator uses CUDA autocast and reports **399/802**. A separate full-precision CUDA pass exporting per-image scores from the same checkpoint gives **400/802**. These are observed counts from distinct inference passes. The selective rows use the two prediction CSVs, sorted by confidence and retaining original row order on ties. Their thresholds are descriptive, estimated on this test set. A deployed threshold would need to be fixed on validation data and tested on new cooking sessions.

[Training output](results/finetune.json) · [Fine-tuned predictions](results/test_predictions_dinov2_finetuned.csv) · [Frozen predictions](results/test_predictions_dinov2_vits14.csv) · [Paired comparison](results/finetune_comparison.json)

## What does knowing the ingredient add?

The dataset noun can stand in for a correctly identified ingredient. I built a lookup using only training images and accepted a frozen DINOv2 prediction when that state had appeared for the ingredient. The rule kept **398 correct among 636 accepted images**. Keeping the 636 highest-confidence predictions kept **350 correct**. At full coverage, replacing a rejected prediction with the ingredient’s most frequent training state recovered 44 additional labels.

All **154** true ingredient–state combinations in the test set also occurred in training. With the correct ingredient tag, this design guarantees the rule can never reject a correct visual prediction on this particular split. For example, caramelized potato is absent from training, but a real potato can caramelize. I would use this disagreement to find examples for annotation before considering it for a controller.

[Experiment, matched-coverage control and wrong-tag stress test](docs/ingredient-context.md) · [Results](results/ingredient_context.json)

## Images and labels

The MIT-States subset contains 5,282 manifest rows across 12 food states. It has 3,694 training, 786 validation and 802 test rows, stratified by state. One training path appears twice. The original image preparation removed exact duplicate file contents before extracting files. The ingredient study collapses the duplicate training path. The image split can share nouns, source sites or similar images across folds.

| Frozen model | Test accuracy | Macro-F1 |
|---|---:|---:|
| DINOv2-S/14 + linear probe | 49.6% | 0.479 |
| CLIP ViT-B/32 + linear probe | 47.8% | 0.464 |
| ResNet-50 + linear probe | 39.3% | 0.374 |
| CLIP ViT-B/32 zero-shot | 32.8% | 0.306 |

A single-rater audit of 48 randomly selected test images found 11 labels unsupported by the image and eight ambiguous. A sliced ingredient can also be raw. These findings motivate labeling preparation, doneness and texture separately. This audit cannot identify a maximum achievable accuracy or establish why this fine-tune plateaued.

[Image results and per-class metrics](results/image_probe_summary.md) · [Label audit](results/label_audit_seed123.csv) · [High-confidence errors](results/figures/failures_dinov2_vits14.png) · [Frozen-model calibration and coverage](results/robot_decision_analysis.json)

## Video and temporal smoothing

The EPIC-KITCHENS subset has 210 training clips and 90 test clips for cut, stir/mix, pour, wash and scoop. Thirteen participants appear in training and five different participants in test. Each encoder saw 16 frames per clip. V-JEPA 2 ViT-L with an attentive probe averaged **61.8% accuracy** across five training seeds (SD 4.6 points). DINOv2-S/14 frame features with mean pooling and a linear probe reached **50.0%**. Backbone size, resolution, pretraining and probe differ, so this comparison cannot isolate the effect of motion. The V-JEPA 2 encoder took 14.7 s per clip on the benchmark CPU versus 1.7 s for DINOv2.

On five synthetic sequences built from held-out web images, exponential smoothing reduced predicted state switches from **47.8 to 27.4** per sequence. Each sequence had 11 true transitions. Mean frame accuracy moved from 42.6% to 43.2%. A separate 15-second real grill clip has predictions but no labeled transition times.

[Clip manifest](data/epic/clips.csv) · [Video probes](results/video_probe_summary.md) · [Smoothing results](results/video_smoothing_summary.json) · [Real-clip predictions](results/demo_pexels_grilled_vegetables_preds.csv)

## CPU deployment

The ONNX benchmark covers the **frozen DINOv2 backbone and fitted linear head**. Median model latency was measured at batch size one on two ARM Neoverse-V2 threads, across 50 calls after five warm-ups. Dynamic INT8 reduced model time from **128.9 to 68.7 ms** and size from **88.5 to 24.3 MB**. Full test accuracy went from 49.6% to 48.9%, with 89.5% prediction agreement. The accuracy loop used batches of up to 32. The fine-tuned checkpoint needs its own export and batch-one accuracy evaluation before assigning it a deployment result.

[ONNX benchmark output](results/onnx_latency.json)

## Reproduce

From the repository root, regenerate the reported comparisons using the committed predictions.

```sh
python3 src/ingredient_context.py
python3 -m pip install numpy
python3 src/compare_finetune.py
python3 src/visibility_gate.py --replay
python3 src/detail_gate.py
python3 -m unittest discover -s tests
```

For training, install `requirements.txt` and follow [the GPU notebook](notebooks/kaggle_t4_full_run.ipynb) for dataset preparation. Check that `data/splits.csv` matches `results/splits.csv` before comparing runs. With the committed frozen head and prepared images:

```sh
python src/finetune.py --epochs 15 --bs 64 --lr 5e-5 --workers 4
python src/export_finetuned_predictions.py
python src/compare_finetune.py
```

Raw images, clips, feature caches and large model checkpoints are regenerated locally. The larger 200-clips-per-class video extension remains unrun.

## Next experiment

Pick one recipe decision, such as when sliced onions reach a specified browning stage. Have two cooks independently mark acceptable transition intervals on whole cooking sessions. Hold out sessions. Compare elapsed time, camera-only and camera-plus-time estimates by early advances, misses and seconds late. This would show when vision adds value over a timer.

## Data and credits

[MIT-States](https://web.mit.edu/phillipi/Public/states_and_transformations/index.html) (Isola, Lim and Adelson) supplies weakly labeled web images. The [download mirror](https://huggingface.co/datasets/AaronWu901225/MIT_states_UT_zappos) is used by the preparation script. [EPIC-KITCHENS](https://epic-kitchens.github.io/) supplies egocentric action clips via the [clip mirror](https://huggingface.co/datasets/lightly-ai/epic-kitchens-100-clips). The unannotated grill demo comes from the [cooking video collection](https://huggingface.co/datasets/MongoDB/cooking-videos-with-captions). Refer to the original datasets and model cards for conditions of use.
