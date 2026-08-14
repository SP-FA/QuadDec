"""Patch selection utilities shared by the new CZSL variants.

The selector deliberately has no dependency on QuadDec.  It exposes the
selected patch sequence as well as its mask so models can use either hard
selection (for attention efficiency) or the mask for auxiliary losses.
"""
import math

import torch
from torch import nn


class SparsePatchSelector(nn.Module):
    """Select a fixed fraction of ViT patches using none/random/learned modes."""

    def __init__(self, dim, ratio=1.0, mode="none"):
        super().__init__()
        if mode not in {"none", "random", "learned"}:
            raise ValueError(f"Unknown sparse patch mode: {mode}")
        self.mode = mode
        self.ratio = ratio
        self.score = nn.Sequential(
            nn.Linear(dim * 2, dim // 2), nn.GELU(), nn.Linear(dim // 2, 1)
        )

    def forward(self, patches, context=None):
        """Return selected patches, a boolean mask, and pre-selection scores."""
        batch, num_patches, dim = patches.shape
        k = max(1, min(num_patches, math.ceil(num_patches * self.ratio)))
        if self.mode == "none" or k == num_patches:
            mask = torch.ones(batch, num_patches, dtype=torch.bool, device=patches.device)
            return patches, mask, torch.zeros(batch, num_patches, device=patches.device)

        if self.mode == "random":
            # A fresh mask in training regularizes the model; a shared random
            # permutation in eval is intentionally avoided for reproducibility.
            if self.training:
                scores = torch.rand(batch, num_patches, device=patches.device)
            else:
                # Fixed pseudo-random order makes the random control
                # reproducible during validation and testing.
                base = torch.arange(num_patches, device=patches.device, dtype=torch.float32)
                scores = torch.frac(torch.sin(base * 12.9898) * 43758.5453)
                scores = scores.unsqueeze(0).expand(batch, -1)
        else:
            if context is None:
                context = patches.mean(dim=1)
            context = context.unsqueeze(1).expand(-1, num_patches, -1)
            scores = self.score(torch.cat([patches, context], dim=-1)).squeeze(-1)

        indices = scores.topk(k, dim=-1).indices
        mask = torch.zeros(batch, num_patches, dtype=torch.bool, device=patches.device)
        mask.scatter_(1, indices, True)
        selected = torch.gather(patches, 1, indices.unsqueeze(-1).expand(-1, -1, dim))
        return selected, mask, scores

    
"""Sparse patch selection for the independent CORE branch."""
class SparsePatchSelector(nn.Module):
    def __init__(self, dim, ratio=1.0, mode="none"):
        super().__init__()
        if mode not in {"none", "random", "learned"}: raise ValueError(f"Unknown sparse patch mode: {mode}")
        self.ratio, self.mode = ratio, mode
        self.score = nn.Sequential(nn.Linear(dim * 2, dim // 2), nn.GELU(), nn.Linear(dim // 2, 1))

    def forward(self, patches, state):
        b, n, d = patches.shape
        k = max(1, min(n, math.ceil(n * self.ratio)))
        if self.mode == "none" or k == n:
            return patches, torch.ones(b, n, dtype=torch.bool, device=patches.device)
        if self.mode == "random":
            if self.training:
                scores = torch.rand(b, n, device=patches.device)
            else:
                # Deterministic pseudo-random ordering keeps evaluation repeatable
                # while remaining a genuine random-patch control.
                base = torch.arange(n, device=patches.device, dtype=torch.float32)
                scores = torch.frac(torch.sin(base * 12.9898) * 43758.5453).expand(b, -1)
        else:
            scores = self.score(torch.cat([patches, state.unsqueeze(1).expand(-1, n, -1)], -1)).squeeze(-1)
        indices = scores.topk(k, -1).indices
        mask = torch.zeros(b, n, dtype=torch.bool, device=patches.device)
        mask.scatter_(1, indices, True)
        return torch.gather(patches, 1, indices.unsqueeze(-1).expand(-1, -1, d)), mask
