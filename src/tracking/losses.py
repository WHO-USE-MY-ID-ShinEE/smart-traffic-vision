from __future__ import annotations

import torch
from torch import nn


class TripletLoss(nn.Module):
    """Batch-hard triplet loss with optional soft margin."""

    def __init__(self, margin: float | None = None) -> None:
        super().__init__()
        self.margin = margin

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        dist = torch.cdist(embeddings, embeddings, p=2)
        same = labels.unsqueeze(0) == labels.unsqueeze(1)
        mask = same & ~torch.eye(labels.size(0), device=labels.device, dtype=torch.bool)

        if mask.any():
            hardest_positive = dist.masked_fill(~mask, -torch.inf).max(dim=1).values
        else:
            hardest_positive = torch.zeros(labels.size(0), device=labels.device)

        diff = labels.unsqueeze(0) != labels.unsqueeze(1)
        hardest_negative = dist.masked_fill(~diff, torch.inf).min(dim=1).values

        if self.margin is None:
            loss = torch.log1p(torch.exp(hardest_positive - hardest_negative))
        else:
            loss = nn.functional.relu(
                hardest_positive - hardest_negative + self.margin
            )
        return loss.mean()
