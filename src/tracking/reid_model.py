from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
from torch import nn
from torchvision import models


def auto_device(device: Optional[str] = None) -> torch.device:
    if device is None or device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


class ReIDModel(nn.Module):
    """ResNet backbone + BNNeck + ID classifier for vehicle ReID."""

    def __init__(
        self,
        num_classes: int,
        backbone_name: str = "resnet50",
        feature_dim: int = 512,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        if backbone_name == "resnet50":
            weights = models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
            backbone = models.resnet50(weights=weights)
        elif backbone_name == "resnet34":
            weights = models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
            backbone = models.resnet34(weights=weights)
        else:
            raise ValueError(f"Unsupported backbone: {backbone_name}")

        backbone_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone

        self.fc = nn.Linear(backbone_dim, feature_dim, bias=False)
        self.bn = nn.BatchNorm1d(feature_dim)
        self.classifier = nn.Linear(feature_dim, num_classes, bias=False)
        self.feature_dim = feature_dim
        self.num_classes = num_classes
        self.backbone_name = backbone_name

    def forward(self, x: torch.Tensor):
        feat = self.backbone(x)
        pre_bn = self.fc(feat)
        post_bn = self.bn(pre_bn)
        logits = self.classifier(post_bn)
        return pre_bn, logits

    def infer(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(x)
        post_bn = self.bn(self.fc(feat))
        return nn.functional.normalize(post_bn, p=2, dim=1)


def load_reid_model(
    checkpoint_path: Path,
    device: Optional[str] = None,
    pretrained: bool = False,
) -> ReIDModel:
    device = auto_device(device)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = ReIDModel(
        num_classes=ckpt["num_classes"],
        backbone_name=ckpt.get("backbone_name", "resnet50"),
        feature_dim=ckpt.get("feature_dim", 512),
        pretrained=pretrained,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    return model.to(device)


def save_reid_checkpoint(
    model: ReIDModel,
    path: Path,
    extra: Optional[dict] = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "num_classes": model.num_classes,
        "feature_dim": model.feature_dim,
        "backbone_name": getattr(model, "backbone_name", "resnet50"),
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)
