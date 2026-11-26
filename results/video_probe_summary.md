| features (frozen) | probe | test acc | test macro-F1 | C (grouped CV) / CV acc |
|---|---|---|---|---|
| V-JEPA 2 ViT-L (16 frames, 256px) | linear, mean-pooled tokens | 0.567 | 0.561 | 0.003 / 0.578 |
| V-JEPA 2 ViT-L (16 frames, 256px) | attentive probe (5 seeds) | 0.618 +- 0.046 | 0.613 +- 0.045 | fixed recipe |
| DINOv2 ViT-S/14 per frame (16 frames, 224px) | linear, mean-pooled tokens | 0.500 | 0.498 | 0.03 / 0.488 |
| DINOv2 ViT-S/14 per frame (16 frames, 224px) | linear, [mean, std] over time | 0.478 | 0.473 | 1.0 / 0.487 |
| DINOv2 ViT-S/14 per frame (16 frames, 224px) | attentive probe (5 seeds) | 0.460 +- 0.044 | 0.456 +- 0.041 | fixed recipe |
