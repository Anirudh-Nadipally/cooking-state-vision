"""Deployable model: frozen backbone + linear head (scaler folded in)."""
import torch, torch.nn as nn
from torchvision import transforms as T

IMAGENET = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
PREPROCESS = T.Compose([T.Resize(256, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224),
                        T.ToTensor(), T.Normalize(*IMAGENET)])

class CookingStateModel(nn.Module):
    """DINOv2 ViT-S/14 (frozen) -> CLS embedding (384) -> linear head -> logits."""
    def __init__(self, head_path="results/head_dinov2_vits14.pt"):
        super().__init__()
        from transformers import AutoModel
        self.backbone = AutoModel.from_pretrained("facebook/dinov2-small").eval()
        h = torch.load(head_path)
        self.labels = h["labels"]
        self.head = nn.Linear(h["weight"].shape[1], h["weight"].shape[0])
        with torch.no_grad():
            self.head.weight.copy_(h["weight"]); self.head.bias.copy_(h["bias"])

    def forward(self, x):  # x: (B,3,224,224) ImageNet-normalised
        return self.head(self.backbone(pixel_values=x).pooler_output)
