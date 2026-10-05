"""Patch selection utilities shared by the new CZSL variants.

The selector deliberately has no dependency on QuadDec.  It exposes the
selected patch sequence as well as its mask so models can use either hard
selection (for attention efficiency) or the mask for auxiliary losses.

All modes now return a (selected, mask, soft_weights) triple so that
downstream losses can compute diversity on differentiable soft weights
instead of the structurally-constant hard binary masks.
"""
import math

import torch
import torch.nn.functional as F
from torch import nn


class SparsePatchSelector(nn.Module):
    def __init__(self, dim, ratio=1.0, mode="none", tau=1.0):
        super().__init__()
        if mode not in {"none", "random", "learned", "ste", "gumbel"}:
            raise ValueError(f"Unknown sparse patch mode: {mode}")
        self.ratio, self.mode = ratio, mode
        self.tau = tau
        self.score = nn.Sequential(
            nn.Linear(dim * 2, dim // 2),
            nn.GELU(),
            nn.Linear(dim // 2, 1)
        )

    def forward(self, patches, state, return_scores=False):
        b, n, d = patches.shape
        k = max(1, min(n, math.ceil(n * self.ratio)))
        if self.mode == "none":
            out = patches, torch.ones(b, n, dtype=torch.bool, device=patches.device), None
            return (*out, None) if return_scores else out
        if self.mode == "random":
            if self.training:
                scores = torch.rand(b, n, device=patches.device)
            else:
                base = torch.arange(n, device=patches.device, dtype=torch.float32)
                scores = torch.frac(torch.sin(base * 12.9898) * 43758.5453).expand(b, -1)
            if k == n:
                mask = torch.ones(b, n, dtype=torch.bool, device=patches.device)
                soft_w = F.softmax(scores, dim=-1)
                out = patches, mask, soft_w
                return (*out, scores) if return_scores else out
            indices = scores.topk(k, -1).indices
            mask = torch.zeros(b, n, dtype=torch.bool, device=patches.device)
            mask.scatter_(1, indices, True)
            soft_weights = F.softmax(scores, dim=-1)
            out = torch.gather(patches, 1, indices.unsqueeze(-1).expand(-1, -1, d)), mask, soft_weights
            return (*out, scores) if return_scores else out
        # --- learned / ste / gumbel ---
        scores = self.score(torch.cat([patches, state.unsqueeze(1).expand(-1, n, -1)], -1)).squeeze(-1)
        # k == n: return all patches, still compute scores for auxiliary losses (e.g. DFL bbox)
        if k == n:
            mask = torch.ones(b, n, dtype=torch.bool, device=patches.device)
            if self.mode == "ste":
                soft_w = F.softmax(scores / self.tau, dim=-1)
            elif self.mode == "gumbel":
                soft_w = F.gumbel_softmax(scores, tau=self.tau, hard=False, dim=-1)
            else:
                soft_w = F.softmax(scores, dim=-1)
            out = patches, mask, soft_w
            return (*out, scores) if return_scores else out
        indices = scores.topk(k, -1).indices
        mask = torch.zeros(b, n, dtype=torch.bool, device=patches.device)
        mask.scatter_(1, indices, True)
        hard_selected = torch.gather(patches, 1, indices.unsqueeze(-1).expand(-1, -1, d))
        if self.mode == "learned":
            soft_weights = F.softmax(scores, dim=-1)
            out = hard_selected, mask, soft_weights
            return (*out, scores) if return_scores else out
        if self.mode == "ste":
            soft_weights = F.softmax(scores / self.tau, dim=-1)
        else:  # gumbel
            soft_weights = F.gumbel_softmax(scores, tau=self.tau, hard=False, dim=-1)
        gathered_soft = torch.gather(soft_weights, 1, indices)  # [B, K]
        # STE: forward == hard selection, backward gradient flows via gathered_soft
        selected = (
            hard_selected
            + gathered_soft.unsqueeze(-1) * hard_selected.detach()
            - gathered_soft.detach().unsqueeze(-1) * hard_selected.detach()
        )
        out = selected, mask, soft_weights
        return (*out, scores) if return_scores else out