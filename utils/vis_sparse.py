"""SparsePatchSelector 可视化工具。

将每轮 refinement、每层特征图的 patch 选择叠加到 CLIP 图像上。
布局：CLIP 图 + 各层 patch 选择。
"""
from __future__ import annotations

import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
import numpy as np
import torch


# CLIP ViT-B/32 归一化统计量（与 utils/misc.py 一致）
CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
CLIP_STD  = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)

IMAGE_SIZE = 224  # CLIP 标准输入尺寸


def _denormalize(img: torch.Tensor) -> np.ndarray:
    """反归一化 CLIP 预处理后的图像张量 → HWC uint8 numpy 数组。"""
    img = img.detach().cpu().float().clone()
    mean = torch.tensor(CLIP_MEAN, dtype=img.dtype).view(3, 1, 1)
    std  = torch.tensor(CLIP_STD,  dtype=img.dtype).view(3, 1, 1)
    img = img * std + mean
    img = img.clamp(0, 1)
    img = img.permute(1, 2, 0).numpy()  # HWC
    return (img * 255).astype(np.uint8)


def _per_layer_mask(mask: torch.Tensor, layer_idx: int, num_layers: int,
                    grid: int) -> np.ndarray:
    pp_layer = grid * grid
    start = layer_idx * pp_layer
    end   = start + pp_layer
    return mask[start:end].view(grid, grid).bool().numpy()


def _per_layer_scores(scores: np.ndarray, layer_idx: int, num_layers: int,
                      grid: int) -> np.ndarray:
    pp_layer = grid * grid
    start = layer_idx * pp_layer
    end   = start + pp_layer
    return scores[start:end].reshape(grid, grid)


# ---------------------------------------------------------------------------
#  图像 Cell（CLIP 224x224 + 网格）
# ---------------------------------------------------------------------------

def _draw_image_cell(ax: plt.Axes, image: np.ndarray, grid: int,
                     patch_size: int, title: str = "CLIP Image",
                     show_grid: bool = True):
    """CLIP 预处理后的 224×224 图像 + 网格线。"""
    ax.imshow(image, extent=(0, IMAGE_SIZE, IMAGE_SIZE, 0))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=11)

    if show_grid:
        for i in range(grid + 1):
            pos = i * patch_size
            ax.axhline(y=pos, color="white", linewidth=0.5, alpha=0.4)
            ax.axvline(x=pos, color="white", linewidth=0.5, alpha=0.4)


# ---------------------------------------------------------------------------
#  纯色 mask cell（Stage 2 top-k）
# ---------------------------------------------------------------------------

def _draw_mask_cell(ax: plt.Axes, layer_mask: np.ndarray, grid: int,
                    patch_size: int):
    ax.set_facecolor("white")
    ax.set_xlim(0, IMAGE_SIZE)
    ax.set_ylim(IMAGE_SIZE, 0)
    ax.set_xticks([])
    ax.set_yticks([])

    for i in range(grid + 1):
        pos = i * patch_size
        ax.axhline(y=pos, color="gray", linewidth=0.5, alpha=0.4)
        ax.axvline(x=pos, color="gray", linewidth=0.5, alpha=0.4)

    for r in range(grid):
        for c in range(grid):
            if not layer_mask[r, c]:
                continue
            rect = mpatches.Rectangle(
                (c * patch_size, r * patch_size),
                patch_size, patch_size,
                linewidth=0, facecolor="red", alpha=0.6,
            )
            ax.add_patch(rect)


# ---------------------------------------------------------------------------
#  纯色 score cell（Stage 1 logit heatmap）
# ---------------------------------------------------------------------------

def _draw_score_cell(ax: plt.Axes, layer_scores: np.ndarray, grid: int,
                     patch_size: int, norm: mcolors.Normalize = None):
    ax.set_facecolor("white")
    ax.set_xlim(0, IMAGE_SIZE)
    ax.set_ylim(IMAGE_SIZE, 0)
    ax.set_xticks([])
    ax.set_yticks([])

    for i in range(grid + 1):
        pos = i * patch_size
        ax.axhline(y=pos, color="gray", linewidth=0.5, alpha=0.4)
        ax.axvline(x=pos, color="gray", linewidth=0.5, alpha=0.4)

    if norm is None:
        # 每层独立归一化
        vmin, vmax = float(layer_scores.min()), float(layer_scores.max())
        if vmin == vmax:
            vmin, vmax = -1.0, 1.0
        norm = mcolors.Normalize(vmin=vmin, vmax=vmax, clip=True)
    cmap = plt.cm.coolwarm

    for r in range(grid):
        for c in range(grid):
            score = float(layer_scores[r, c])
            color = cmap(norm(score))
            rect = mpatches.Rectangle(
                (c * patch_size, r * patch_size),
                patch_size, patch_size,
                linewidth=0, facecolor=color, alpha=0.8,
            )
            ax.add_patch(rect)


# ---------------------------------------------------------------------------
#  行绘制
# ---------------------------------------------------------------------------

def _draw_mask_row(axes, row_idx, image, patch_masks, round_idx,
                   num_layers, grid, patch_size):
    _draw_image_cell(axes[row_idx, 0], image, grid, patch_size)
    for l in range(num_layers):
        layer_mask = _per_layer_mask(patch_masks[round_idx], l, num_layers, grid)
        _draw_mask_cell(axes[row_idx, 1 + l], layer_mask, grid, patch_size)


def _draw_score_row(axes, row_idx, image, scores_np,
                    num_layers, grid, patch_size, global_norm=None):
    _draw_image_cell(axes[row_idx, 0], image, grid, patch_size)
    for l in range(num_layers):
        layer_scores = _per_layer_scores(scores_np, l, num_layers, grid)
        _draw_score_cell(axes[row_idx, 1 + l], layer_scores, grid, patch_size,
                         norm=global_norm)


# ---------------------------------------------------------------------------
#  主入口
# ---------------------------------------------------------------------------

def visualize_sparse_patches(
    image_tensor: torch.Tensor,
    patch_masks: torch.Tensor,
    layer_indices: list,
    attr_str: str,
    obj_str: str,
    save_path: str,
    selector_scores: torch.Tensor = None,
    # --- 可选的 train 样本 ---
    train_image_tensor: torch.Tensor = None,
    train_selector_scores: torch.Tensor = None,
    train_attr_str: str = "",
    train_obj_str: str = "",
):
    """生成并保存 sparse patch 选择可视化图。

    布局:
      Col 0: CLIP 预处理图 + 网格
      Col 1..: 各层 patch 选择

    行顺序:
      Row 0..R-1: 每轮 refinement 的 mask（如有）
      Row R:     val per-layer 归一化 scores（各层独立 vmin/vmax）
      Row R+1:   val 统一归一化 scores（全局 vmin/vmax，观察注意力在哪层）
      Row R+2:   train per-layer 归一化 scores（如有 train 样本）
      Row R+3:   train 统一归一化 scores（如有 train 样本）
    """
    draw_mask = patch_masks is not None
    draw_score = selector_scores is not None
    has_train = train_selector_scores is not None
    if not draw_mask and not draw_score:
        raise ValueError("至少需要 patch_masks 或 selector_scores 之一非 None")

    total_patches = (
        patch_masks.shape[1] if draw_mask else len(selector_scores)
    )
    num_layers = len(layer_indices) if layer_indices else total_patches // (7 * 7)

    pp_layer = total_patches // num_layers
    grid = int(math.isqrt(pp_layer))
    if grid * grid != pp_layer:
        raise ValueError(
            f"patches per layer ({pp_layer}) 非完全平方数。"
            f"total_patches={total_patches}, num_layers={num_layers}"
        )
    patch_size = IMAGE_SIZE // grid

    image = _denormalize(image_tensor)

    # ---- 覆盖率 ----
    coverage = 1.0
    rounds = 1
    if draw_mask:
        rounds = patch_masks.shape[0]
        spatial_bool_per_round = []
        for r in range(rounds):
            agg = np.zeros((grid, grid), dtype=bool)
            for l in range(num_layers):
                agg = agg | _per_layer_mask(patch_masks[r], l, num_layers, grid)
            spatial_bool_per_round.append(agg)
        if rounds > 1:
            intersection = np.ones((grid, grid), dtype=bool)
            union_ = np.zeros((grid, grid), dtype=bool)
            for sb in spatial_bool_per_round:
                intersection = intersection & sb
                union_ = union_ | sb
            coverage = intersection.sum() / max(union_.sum(), 1)

    # ---- 布局 ----
    n_cols = num_layers + 1  # CLIP image + 各层
    mask_rows = rounds if draw_mask else 0
    val_score_rows = 2 if draw_score else 0   # per-layer + unified
    train_score_rows = 2 if has_train else 0  # per-layer + unified
    n_rows = mask_rows + val_score_rows + train_score_rows

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(2.5 * n_cols, 2.8 * n_rows),
        squeeze=False,
    )

    row_idx = 0

    # ---- mask 行 ----
    if draw_mask:
        for r in range(rounds):
            _draw_mask_row(
                axes, row_idx + r, image, patch_masks, r,
                num_layers, grid, patch_size,
            )
            axes[row_idx + r, 0].set_ylabel(
                f"Round {r + 1}", fontsize=10, fontweight="bold",
                rotation=0, labelpad=20, va="center",
            )
        row_idx += rounds

    # ---- val: per-layer 归一化 scores ----
    if draw_score:
        scores_np = selector_scores.detach().cpu().float().numpy()
        _draw_score_row(
            axes, row_idx, image, scores_np,
            num_layers, grid, patch_size,
        )
        axes[row_idx, 0].set_ylabel(
            "Per-Layer", fontsize=10, fontweight="bold",
            rotation=0, labelpad=20, va="center",
        )
        row_idx += 1

        # ---- val: 统一归一化 scores ----
        global_vmin = float(scores_np.min())
        global_vmax = float(scores_np.max())
        if global_vmin == global_vmax:
            global_vmin, global_vmax = -1.0, 1.0
        global_norm = mcolors.Normalize(
            vmin=global_vmin, vmax=global_vmax, clip=True,
        )
        _draw_score_row(
            axes, row_idx, image, scores_np,
            num_layers, grid, patch_size, global_norm=global_norm,
        )
        axes[row_idx, 0].set_ylabel(
            "Unified", fontsize=10, fontweight="bold",
            rotation=0, labelpad=20, va="center",
        )
        row_idx += 1

    # ---- train: per-layer + 统一归一化 scores ----
    if has_train:
        train_image = _denormalize(train_image_tensor)
        train_scores_np = train_selector_scores.detach().cpu().float().numpy()

        # per-layer
        _draw_score_row(
            axes, row_idx, train_image, train_scores_np,
            num_layers, grid, patch_size,
        )
        axes[row_idx, 0].set_ylabel(
            "Tr Per-Layer", fontsize=10, fontweight="bold",
            rotation=0, labelpad=20, va="center",
        )
        row_idx += 1

        # unified
        t_global_vmin = float(train_scores_np.min())
        t_global_vmax = float(train_scores_np.max())
        if t_global_vmin == t_global_vmax:
            t_global_vmin, t_global_vmax = -1.0, 1.0
        t_global_norm = mcolors.Normalize(
            vmin=t_global_vmin, vmax=t_global_vmax, clip=True,
        )
        _draw_score_row(
            axes, row_idx, train_image, train_scores_np,
            num_layers, grid, patch_size, global_norm=t_global_norm,
        )
        axes[row_idx, 0].set_ylabel(
            "Tr Unified", fontsize=10, fontweight="bold",
            rotation=0, labelpad=20, va="center",
        )
        row_idx += 1

    # ---- 列标题（仅第 0 行设置） ----
    axes[0, 0].set_title("CLIP Image", fontsize=11)
    for l in range(num_layers):
        axes[0, 1 + l].set_title(f"L{layer_indices[l]}", fontsize=11)

    # ---- 底部文字 ----
    bottom_parts = []
    if has_train:
        bottom_parts.append(f"Train GT: {train_attr_str} {train_obj_str}")
    if draw_score:
        bottom_parts.append(f"Val GT: {attr_str} {obj_str}")
    if draw_mask:
        bottom_parts.append(f"Coverage: {coverage:.1%}")
    if draw_score:
        scores_np = selector_scores.detach().cpu().float().numpy()
        smin = float(scores_np.min())
        smax = float(scores_np.max())
        bottom_parts.append(f"Score: [{smin:.2f}, {smax:.2f}]")
    fig.text(0.5, 0.01, "    |    ".join(bottom_parts),
             ha="center", va="bottom", fontsize=11, family="monospace")

    plt.tight_layout(rect=[0.08, 0.04, 1, 1])
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)