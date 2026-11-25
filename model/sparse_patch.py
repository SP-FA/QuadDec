"""Patch selection utilities shared by the CZSL variants.

The selector deliberately has no dependency on the main models.  It exposes the
selected patch sequence as well as its mask so models can use either hard
selection (for attention efficiency) or the mask for auxiliary losses.

``SparsePatchSelector`` scores patches with cross-attention dot products
(Q(state) · K(patches)) and uses a straight-through estimator so the hard
top-k selection still receives a gradient.
"""
import math

import torch
import torch.nn.functional as F
from torch import nn


def last_layer_threshold_mask(scores, n_per_layer, threshold=0.5, k_min=5,
                              k_max_ratio=0.5, degenerate_eps=1e-3):
    """末层 logit 阈值选择，mask 平铺到所有层。

    对每个样本取末层 n 个 logit 做 min-max 归一化后阈值划分：

        s' = (s - min) / (max - min)
        k  = clamp(count(s' > threshold), k_min, k_max)

    min-max 对平移/缩放不变，因此"全体抬分"无法影响选择。
    退化保护：值域 < eps × 典型量级 时视为无区分度，k 直接取 k_max。
    末层选中的 n 维位置 mask 平铺到每一层（层特征按层序拼接）。

    Args:
        scores:      [B, L*n] 末层 logit 排在最后的特征拼接顺序。
        n_per_layer: 每层 patch 数 n。
        threshold:   min-max 归一化后的阈值（0.5 = 值域上半区）。
        k_min/k_max_ratio: 选取数下界 / 上界比例（k_max = ceil(n * ratio)）。
        degenerate_eps: 退化判据的相对系数。

    Returns:
        mask:       [B, L*n] bool，末层 49 维 mask 在每层上重复。
        k:          [B] long，每样本选取数。
        degenerate: [B] bool，是否触发退化保护。
    """
    b, total = scores.shape
    n = n_per_layer
    n_layers = total // n
    last = scores[:, -n:]  # [B, n] 末层 logits

    s_min = last.min(dim=-1).values
    s_max = last.max(dim=-1).values
    rng = s_max - s_min
    scale = last.abs().mean(dim=-1)
    degenerate = rng < degenerate_eps * (scale + 1e-6)  # 无区分度

    k_max = min(n, max(1, math.ceil(n * k_max_ratio)))
    s_norm = (last - s_min.unsqueeze(-1)) / rng.clamp_min(1e-9).unsqueeze(-1)
    count = (s_norm > threshold).sum(dim=-1)
    k = count.clamp(min=k_min, max=k_max)
    k = torch.where(degenerate, torch.full_like(k, k_max), k)

    # 末层 top-k 位置：过线位置必然在 top-k 内（阈值划分与排序同构），
    # count < k_min 时按 logit 排名自动补足
    order = last.argsort(-1, descending=True)                     # [B, n]
    ranks = torch.arange(n, device=scores.device).view(1, -1)
    picked = (ranks < k.unsqueeze(-1)).long()                     # [B, n]
    mask_49 = torch.zeros(b, n, dtype=torch.long, device=scores.device)
    mask_49 = mask_49.scatter(1, order, picked).bool()
    mask = mask_49.repeat(1, n_layers)                            # [B, L*n]
    return mask, k, degenerate


class SparsePatchSelector(nn.Module):
    def __init__(self, dim, ratio=1.0, tau=1.0):
        super().__init__()
        self.ratio = ratio
        self.tau = tau
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)

    def _compute_scores(self, patches, state):
        """Cross-attention dot-product relevance scores."""
        b, n, d = patches.shape
        Q = self.q_proj(state)                                          # [B, C]
        K = self.k_proj(patches)                                        # [B, N, C]
        return (Q.unsqueeze(1) @ K.transpose(1, 2)).squeeze(1) / math.sqrt(d)  # [B, N]

    def _ste_selected(self, patches, indices, scores):
        """STE forward: hard selection in forward, soft gradient in backward."""
        d = patches.shape[-1]
        hard_selected = torch.gather(patches, 1, indices.unsqueeze(-1).expand(-1, -1, d))

        soft_weights = F.gumbel_softmax(scores, tau=self.tau, hard=False, dim=-1)
        gathered_soft = torch.gather(soft_weights, 1, indices)  # [B, K]
        selected = (
            hard_selected
            + gathered_soft.unsqueeze(-1) * hard_selected.detach()
            - gathered_soft.detach().unsqueeze(-1) * hard_selected.detach()
        )
        return selected, soft_weights

    def forward(self, patches, state):
        b, n, d = patches.shape
        k = max(1, min(n, math.ceil(n * self.ratio)))

        scores = self._compute_scores(patches, state)

        # k == n: all patches selected — still compute scores for auxiliary losses
        if k == n:
            mask = torch.ones(b, n, dtype=torch.bool, device=patches.device)
            return patches, mask, F.softmax(scores / self.tau, dim=-1)

        # k < n: top-k sparse selection
        indices = scores.topk(k, -1).indices
        mask = torch.zeros(b, n, dtype=torch.bool, device=patches.device)
        mask.scatter_(1, indices, True)
        selected, soft_weights = self._ste_selected(patches, indices, scores)
        return selected, mask, soft_weights