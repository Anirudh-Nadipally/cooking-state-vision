# When should the camera abstain?

The image classifier can return a food state or defer its answer. This study measures **correct answers retained, wrong answers retained and images deferred**. Testing every condition on the same images exposes failures hidden by accuracy on an ever-smaller accepted subset.

## Protocol

- **Confidence.** Take the median top-class probability on 786 original validation crops, separately for each frozen or fine-tuned model. The initial confidence thresholds were 0.3884 and 0.5138. Freeze them before scoring the test conditions.
- **Detail.** After the first stress test, add a four-neighbor luminance Laplacian. Divide the mean absolute response by the standard deviation of luminance so that simple dimming largely cancels out. Set the minimum detail at the fifth percentile of original validation crops (0.1111). This statistic measures spatial variation and can respond to texture and noise as well as optical sharpness.
- **Fair comparator.** The combined fine-tuned policy accepts 372/786 on clean validation. Raise the confidence-only cutoff to 0.5366 to accept precisely the same count. Both policies use the same test inputs. Their test coverage can differ.
- **Visibility conditions.** Apply transformations after the 224×224 center crop. For dimming, multiply sRGB channel values by 0.45. For resolution loss, area-downsample to 28×28 or 56×56 and bilinearly enlarge. Horizontal blur uses a 15-pixel box filter with replicated boundaries. The blank control sets every pixel to the normalization mean.
- **Sequence.** The initial protocol covered original, dim, 28×28, dim plus 28×28, and blank. The image-detail rule was designed after inspecting these results. The 56×56 and directional blur conditions were subsequent transfer checks on the same 802 underlying images. The thresholds stayed fixed throughout the transfer run. The validation set also served for fine-tune checkpoint selection.

## Results on the fine-tuned checkpoint

Each entry is **correct accepted / wrong accepted / deferred** out of 802. Both policies accepted the same number of original validation images.

| Test input | Matched confidence only | Confidence and image detail |
|---|---:|---:|
| Original | 268 / 122 / 412 | 261 / 125 / 416 |
| Dimmed | 259 / 120 / 423 | 253 / 124 / 425 |
| 56×56 detail | 197 / 139 / 466 | 0 / 1 / 801 |
| 15-pixel horizontal blur | 96 / 76 / 630 | 11 / 17 / 774 |
| 28×28 detail | 107 / 130 / 565 | 0 / 0 / 802 |
| Dimmed with 28×28 detail | 83 / 130 / 589 | 0 / 0 / 802 |
| Uniform blank | 0 / 0 / 802 | 0 / 0 / 802 |

Severe resolution loss illustrates what the added rule buys and what it costs. It catches the corruption by deferring the entire input condition, including every image the model could have answered correctly. On clean images, the combined rule gave up 7 correct answers and retained 3 additional wrong answers versus the matched comparator.

On the 15-pixel directional blur transfer check, the combined rule kept **11 correct and 17 wrong** answers. Confidence alone kept **96 correct and 76 wrong**. Brightness, blur direction, texture, and exposure interact differently in real cameras. This study uses digital perturbations of web images. It cannot estimate how often these failures occur in an actual cooking session.

## Inspect one photo

Install the project requirements, then run from the repository root:

```sh
python src/detail_gate.py --image /path/to/photo.jpg
```

This runs the frozen DINOv2 model with the committed linear head. Its first run downloads the public backbone. The JSON response contains the top candidate, its confidence, an image-detail score, and a decision of `accept`, `defer_low_confidence`, or `defer_low_detail`. A deferred response has a null accepted label. This command was smoke-tested on an image using the actual model. It does not actuate hardware.

## Reproduce

The scores and image-detail indices are committed as compressed CSVs. Recompute the tables without GPU inference or downloading any photos:

```sh
python src/visibility_gate.py --replay
python src/detail_gate.py
python src/plot_visibility.py
python -m unittest discover -s tests
```

The detail comparison uses NumPy. Figure rendering uses Matplotlib. To repeat model inference, first prepare the data and fine-tuned checkpoint following the main README, then run `python src/visibility_gate.py` and `python src/detail_gate.py --record`. The recorded scores were produced with full-precision PyTorch inference on the T4. The frozen-model ONNX benchmarks elsewhere in the repository use a different inference backend.

[Confidence-only results for both models](../results/visibility_gate.json) · [Matched comparisons for both models](../results/detail_gate.json)
