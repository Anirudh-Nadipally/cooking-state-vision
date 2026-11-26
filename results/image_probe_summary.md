## Image probe comparison (held-out test split)

| backbone (frozen) | feat dim | test acc [95% CI] | test macro-F1 [95% CI] | val acc | extract s/img (CPU) |
|---|---|---|---|---|---|
| clip_vitb32 | 512 | 0.478 [0.443, 0.510] | 0.464 [0.424, 0.500] | 0.476 | 78 ms |
| dinov2_vits14 | 384 | 0.496 [0.464, 0.529] | 0.479 [0.439, 0.515] | 0.458 | 145 ms |
| resnet50_in1k | 2048 | 0.393 [0.362, 0.428] | 0.374 [0.336, 0.411] | 0.385 | 91 ms |

CLIP ViT-B/32 zero-shot (prompt ensemble, no training): test acc 0.328, macro-F1 0.306

### Paired comparisons vs DINOv2 (same 802 test images)

| A vs B | acc diff A-B [95% paired bootstrap CI] | A right/B wrong | A wrong/B right | McNemar exact p |
|---|---|---|---|---|
| dinov2_vits14 vs clip_vitb32 | +0.019 [-0.020, +0.055] | 115 | 100 | 0.34 |
| dinov2_vits14 vs resnet50_in1k | +0.103 [+0.064, +0.142] | 163 | 80 | 1.09e-07 |

## DINOv2 per-class (test)

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| browned | 0.450 | 0.300 | 0.360 | 60 |
| burnt | 0.607 | 0.486 | 0.540 | 35 |
| caramelized | 0.453 | 0.537 | 0.492 | 108 |
| cooked | 0.426 | 0.388 | 0.406 | 67 |
| crushed | 0.452 | 0.304 | 0.364 | 46 |
| diced | 0.457 | 0.430 | 0.443 | 86 |
| melted | 0.529 | 0.321 | 0.400 | 28 |
| peeled | 0.712 | 0.638 | 0.673 | 58 |
| pureed_mashed | 0.457 | 0.546 | 0.498 | 108 |
| raw | 0.564 | 0.677 | 0.615 | 65 |
| sliced | 0.523 | 0.620 | 0.568 | 108 |
| whipped | 0.414 | 0.364 | 0.387 | 33 |

## DINOv2 top confusions (true -> predicted, count / class support)

- caramelized -> sliced: 13/108
- diced -> pureed_mashed: 11/86
- caramelized -> cooked: 11/108
- sliced -> caramelized: 10/108
- diced -> caramelized: 10/86
- crushed -> caramelized: 10/46
- cooked -> raw: 10/67
- crushed -> pureed_mashed: 9/46
