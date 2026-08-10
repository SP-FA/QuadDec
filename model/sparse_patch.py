"""Independent sparse patch selector used by the CSPQ model."""
import math
import torch
from torch import nn


class SparsePatchSelector(nn.Module):
    def __init__(self, dim, ratio=1.0, mode="none"):
        super().__init__()
        if mode not in {"none", "random", "learned"}:
            raise ValueError(f"Unknown sparse patch mode: {mode}")
        self.ratio, self.mode = ratio, mode
        self.score = nn.Sequential(nn.Linear(dim * 2, dim // 2), nn.GELU(), nn.Linear(dim // 2, 1))

    def forward(self, patches, context):
        b, n, d = patches.shape
        k = max(1, min(n, math.ceil(n * self.ratio)))
        if self.mode == "none" or k == n:
            return patches, torch.ones(b, n, dtype=torch.bool, device=patches.device)
        if self.mode == "random":
            if self.training:
                scores = torch.rand(b, n, device=patches.device)
            else:
                base = torch.arange(n, device=patches.device, dtype=torch.float32)
                scores = torch.frac(torch.sin(base * 12.9898) * 43758.5453).expand(b, -1)
        else:
            scores = self.score(torch.cat([patches, context.unsqueeze(1).expand(-1, n, -1)], -1)).squeeze(-1)
        ids = scores.topk(k, -1).indices
        mask = torch.zeros(b, n, dtype=torch.bool, device=patches.device)
        mask.scatter_(1, ids, True)
        return torch.gather(patches, 1, ids.unsqueeze(-1).expand(-1, -1, d)), mask
