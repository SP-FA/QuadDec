"""SparsePatchSelector 可视化工具。

将每轮 refinement、每层特征图的 patch 选择叠加到 CLIP 图像上。
布局：CLIP 图 + 各层 patch 选择 / score 热力图 / attr attention。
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


def _per_layer_attn(attn_map: np.ndarray, layer_idx: int, num_layers: int,
                    grid: int) -> np.ndarray:
    """从展平的 attention map 中提取单层 [grid, grid]，未选中位置为 NaN。"""
    pp_layer = grid * grid
    start = layer_idx * pp_layer
    end   = start + pp_layer
    return attn_map[start:end].reshape(grid, grid)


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
#  attr attention cell（仅选中 patch 填色，未选中保持白色）
# ---------------------------------------------------------------------------

ATTN_CMAP = plt.cm.coolwarm  # 红→蓝，与 score 行一致


def _draw_attn_cell(ax: plt.Axes, layer_attn: np.ndarray, grid: int,
                     patch_size: int, norm: mcolors.Normalize = None):
    """绘制单层 attention 热力图。仅对非 NaN（选中）patch 填色，未选中留白。"""
    ax.set_facecolor("white")
    ax.set_xlim(0, IMAGE_SIZE)
    ax.set_ylim(IMAGE_SIZE, 0)
    ax.set_xticks([])
    ax.set_yticks([])

    for i in range(grid + 1):
        pos = i * patch_size
        ax.axhline(y=pos, color="gray", linewidth=0.5, alpha=0.4)
        ax.axvline(x=pos, color="gray", linewidth=0.5, alpha=0.4)

    valid_mask = ~np.isnan(layer_attn)
    if norm is None:
        if valid_mask.any():
            vmin, vmax = float(layer_attn[valid_mask].min()), float(layer_attn[valid_mask].max())
        else:
            vmin, vmax = -1.0, 1.0
        if vmin == vmax:
            vmin, vmax = vmin - 0.1, vmax + 0.1
        norm = mcolors.Normalize(vmin=vmin, vmax=vmax, clip=True)

    for r in range(grid):
        for c in range(grid):
            val = layer_attn[r, c]
            if np.isnan(val):
                continue  # 未选中 → 白色
            color = ATTN_CMAP(norm(float(val)))
            rect = mpatches.Rectangle(
                (c * patch_size, r * patch_size),
                patch_size, patch_size,
                linewidth=0, facecolor=color, alpha=0.85,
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


def _draw_attn_row(axes, row_idx, image, attn_map,
                   num_layers, grid, patch_size, global_norm=None):
    _draw_image_cell(axes[row_idx, 0], image, grid, patch_size)
    for l in range(num_layers):
        layer_attn = _per_layer_attn(attn_map, l, num_layers, grid)
        _draw_attn_cell(axes[row_idx, 1 + l], layer_attn, grid, patch_size,
                        norm=global_norm)


# ---------------------------------------------------------------------------
#  attention 权重 scatter
# ---------------------------------------------------------------------------

def _scatter_attn(attn_weights: np.ndarray, mask: np.ndarray,
                  total_patches: int) -> np.ndarray:
    """将 attention 权重按 selection mask 散列到展平 patch 数组。

    Args:
        attn_weights: [k] 选中 patch 的 attention 权重（已平均 heads）。
        mask:         [total_patches] bool 选择掩码。
        total_patches: int.

    Returns:
        [total_patches] 数组，选中位置为 attn 权重，其余为 NaN。
    """
    attn_map = np.full(total_patches, np.nan)
    if len(attn_weights) == total_patches:
        # 权重已对齐全量 patch（key-mask attention 直接输出全长），未选中处置 NaN
        attn_map[:] = attn_weights
        attn_map[~mask.astype(bool)] = np.nan
        return attn_map
    sel_idx = np.where(mask)[0]
    if len(sel_idx) == len(attn_weights):
        attn_map[sel_idx] = attn_weights
    else:
        # 截断或补零（防御性）
        n = min(len(sel_idx), len(attn_weights))
        attn_map[sel_idx[:n]] = attn_weights[:n]
    return attn_map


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
    # --- 可选的 attr attention ---
    attn_weights: np.ndarray = None,
    # --- 可选的 train 样本 ---
    train_image_tensor: torch.Tensor = None,
    train_selector_scores: torch.Tensor = None,
    train_attn_weights: np.ndarray = None,
    train_attr_str: str = "",
    train_obj_str: str = "",
):
    """生成并保存 sparse patch 选择可视化图。

    布局:
      Col 0: CLIP 预处理图 + 网格
      Col 1..: 各层 patch 选择

    行顺序（从上到下）:
      Row 0..R-1: 每轮 refinement 的 mask（如有）
      — selector scores —
      Row R:     val per-layer 归一化 scores
      Row R+1:   val 统一归一化 scores
      — attr attention —
      Row R+2:   val per-layer 归一化 attn（仅选中 patch 填色）
      Row R+3:   val 统一归一化 attn
      — train（如有）—
      Row R+4:   train per-layer scores
      Row R+5:   train unified scores
      Row R+6:   train per-layer attn
      Row R+7:   train unified attn
    """
    draw_mask = patch_masks is not None
    draw_score = selector_scores is not None
    draw_attn = attn_weights is not None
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

    # ---- attention scatter ----
    val_attn_map = None
    if draw_attn and draw_mask:
        mask_np = patch_masks[0].bool().cpu().numpy()  # round 0 mask
        val_attn_map = _scatter_attn(attn_weights, mask_np, total_patches)

    train_attn_map = None
    train_mask_np = None
    if has_train and train_attn_weights is not None and draw_mask:
        train_mask_np = patch_masks[0].bool().cpu().numpy()
        train_attn_map = _scatter_attn(train_attn_weights, train_mask_np, total_patches)

    # ---- 布局 ----
    n_cols = num_layers + 1
    mask_rows = rounds if draw_mask else 0
    val_score_rows = 2 if draw_score else 0
    val_attn_rows = 2 if (draw_attn and val_attn_map is not None) else 0
    train_score_rows = 2 if has_train else 0
    train_attn_rows = 2 if (has_train and train_attn_map is not None) else 0
    n_rows = mask_rows + val_score_rows + val_attn_rows + train_score_rows + train_attn_rows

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

    # ---- val: attr attention ----
    if val_attn_map is not None:
        # per-layer
        _draw_attn_row(
            axes, row_idx, image, val_attn_map,
            num_layers, grid, patch_size,
        )
        axes[row_idx, 0].set_ylabel(
            "Attn PL", fontsize=10, fontweight="bold",
            rotation=0, labelpad=20, va="center",
        )
        row_idx += 1

        # unified
        valid = val_attn_map[~np.isnan(val_attn_map)]
        if len(valid) > 0:
            a_vmin, a_vmax = float(valid.min()), float(valid.max())
        else:
            a_vmin, a_vmax = -1.0, 1.0
        if a_vmin == a_vmax:
            a_vmin, a_vmax = a_vmin - 0.1, a_vmax + 0.1
        attn_global_norm = mcolors.Normalize(
            vmin=a_vmin, vmax=a_vmax, clip=True,
        )
        _draw_attn_row(
            axes, row_idx, image, val_attn_map,
            num_layers, grid, patch_size, global_norm=attn_global_norm,
        )
        axes[row_idx, 0].set_ylabel(
            "Attn Uni", fontsize=10, fontweight="bold",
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

    # ---- train: attr attention ----
    if train_attn_map is not None:
        # per-layer
        _draw_attn_row(
            axes, row_idx, train_image, train_attn_map,
            num_layers, grid, patch_size,
        )
        axes[row_idx, 0].set_ylabel(
            "Tr Att PL", fontsize=10, fontweight="bold",
            rotation=0, labelpad=20, va="center",
        )
        row_idx += 1

        # unified
        t_valid = train_attn_map[~np.isnan(train_attn_map)]
        if len(t_valid) > 0:
            ta_vmin, ta_vmax = float(t_valid.min()), float(t_valid.max())
        else:
            ta_vmin, ta_vmax = -1.0, 1.0
        if ta_vmin == ta_vmax:
            ta_vmin, ta_vmax = ta_vmin - 0.1, ta_vmax + 0.1
        t_attn_global_norm = mcolors.Normalize(
            vmin=ta_vmin, vmax=ta_vmax, clip=True,
        )
        _draw_attn_row(
            axes, row_idx, train_image, train_attn_map,
            num_layers, grid, patch_size, global_norm=t_attn_global_norm,
        )
        axes[row_idx, 0].set_ylabel(
            "Tr Att Uni", fontsize=10, fontweight="bold",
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

    plt.tight_layout(rect=[0.10, 0.04, 1, 1])
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)