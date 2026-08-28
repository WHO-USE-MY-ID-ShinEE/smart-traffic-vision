from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.tracking.dataset import create_reid_loaders
from src.tracking.evaluate import evaluate_split
from src.tracking.losses import TripletLoss
from src.tracking.reid_model import (
    ReIDModel,
    auto_device,
    save_reid_checkpoint,
)


class ReIDTrainer:
    def __init__(
        self,
        model: ReIDModel,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        cfg: Optional[dict] = None,
        device: Optional[str] = None,
    ) -> None:
        cfg = cfg or {}
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = auto_device(device)
        self.model.to(self.device)

        self.lr = cfg.get("lr", 3.5e-4)
        self.weight_decay = cfg.get("weight_decay", 5e-4)
        self.warmup_epochs = cfg.get("warmup_epochs", 5)
        self.epochs = cfg.get("epochs", 60)
        self.val_every = cfg.get("val_every", 1)
        self.use_amp = bool(cfg.get("use_amp", False)) and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, self._lr_lambda
        )
        self.id_criterion = nn.CrossEntropyLoss()
        self.triplet_loss = TripletLoss()

    def _lr_lambda(self, epoch: int) -> float:
        if epoch < self.warmup_epochs:
            return (epoch + 1) / max(1, self.warmup_epochs)
        progress = (epoch - self.warmup_epochs) / max(
            1, self.epochs - self.warmup_epochs
        )
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    def _train_epoch(self, epoch: int, total: int) -> Dict[str, float]:
        self.model.train()
        total_loss = 0.0
        total_id = 0.0
        total_triplet = 0.0
        steps = 0
        bar = tqdm(self.train_loader, desc=f"Epoch {epoch}/{total}", leave=False)
        for images, labels, _ in bar:
            images = images.to(self.device)
            labels = labels.to(self.device)

            self.optimizer.zero_grad()
            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=self.use_amp,
            ):
                pre_bn, logits = self.model(images)
                id_loss = self.id_criterion(logits, labels)
                triplet_loss = self.triplet_loss(pre_bn, labels)
                loss = id_loss + triplet_loss

            if self.use_amp:
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                self.optimizer.step()

            total_loss += loss.item()
            total_id += id_loss.item()
            total_triplet += triplet_loss.item()
            steps += 1
            bar.set_postfix(loss=f"{loss.item():.4f}")

        return {
            "loss": total_loss / max(1, steps),
            "id_loss": total_id / max(1, steps),
            "triplet_loss": total_triplet / max(1, steps),
        }

    def fit(
        self,
        epochs: Optional[int] = None,
        output_dir: Optional[Path] = None,
        checkpoint_name: str = "veri_reid_best.pth",
        save_every: Optional[int] = None,
    ) -> List[Dict[str, float]]:
        epochs = epochs or self.epochs
        save_every = save_every or self.epochs
        best_mAP = -1.0
        history: List[Dict[str, float]] = []

        for epoch in range(1, epochs + 1):
            train_metrics = self._train_epoch(epoch, epochs)
            self.scheduler.step()
            metrics = {"epoch": epoch, **train_metrics}

            if self.val_loader is not None and (
                epoch % self.val_every == 0 or epoch == epochs
            ):
                val_metrics = evaluate_split(self.model, self.val_loader, self.device)
                metrics.update(
                    {f"val_{key}": value for key, value in val_metrics.items()}
                )
                if val_metrics["mAP"] > best_mAP:
                    best_mAP = val_metrics["mAP"]
                    if output_dir is not None:
                        save_reid_checkpoint(
                            self.model,
                            Path(output_dir) / checkpoint_name,
                            extra={"epoch": epoch, "val_mAP": best_mAP},
                        )

            history.append(metrics)
            if output_dir is not None and (epoch % save_every == 0 or epoch == epochs):
                save_reid_checkpoint(
                    self.model,
                    Path(output_dir) / f"veri_reid_epoch{epoch}.pth",
                    extra={"epoch": epoch, "history": history[-1]},
                )

            summary = {k: round(v, 4) for k, v in metrics.items() if isinstance(v, float)}
            tqdm.write(f"Epoch {epoch:02d}: {summary}")

        return history


def train_reid(
    veri_cfg: dict,
    tracking_cfg: dict,
    epochs: Optional[int] = None,
    device: Optional[str] = None,
    output_dir: Optional[Path] = None,
    checkpoint_name: Optional[str] = None,
) -> tuple:
    reid_cfg = tracking_cfg["reid"]
    train_loader, val_loader, num_classes, _ = create_reid_loaders(
        veri_cfg, reid_cfg
    )
    model = ReIDModel(
        num_classes=num_classes,
        backbone_name=reid_cfg.get("backbone", "resnet50"),
        feature_dim=reid_cfg.get("feature_dim", 512),
        pretrained=reid_cfg.get("pretrained", True),
    )
    trainer = ReIDTrainer(model, train_loader, val_loader, reid_cfg, device)
    history = trainer.fit(
        epochs=epochs,
        output_dir=output_dir or reid_cfg.get("output_dir"),
        checkpoint_name=checkpoint_name or reid_cfg.get("checkpoint_name"),
        save_every=reid_cfg.get("save_every"),
    )
    return model, history
