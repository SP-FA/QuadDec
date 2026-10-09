"""SparsePatchSelector 可视化工具。

将每轮 refinement、每层特征图的 patch 选择叠加到原始图像上。
布局：每行最左侧为原图，右侧为各层的纯色 patch + 网格（无底图）。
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
    """取第 layer_idx 层的空间 mask → [grid, grid] bool。

    Args:
        mask: [total_patches] boolean
        layer_idx: 该层在 multi-scale concat 中的索引 (0-based)
        num_layers: 总层数
        grid: 每层的 patch grid 尺寸（如 ViT-B/32=7, ViT-L/14=14）
    """
    pp_layer = grid * grid
    start = layer_idx * pp_layer
    end   = start + pp_layer
    return mask[start:end].view(grid, grid).bool().numpy()


def _per_layer_scores(scores: np.ndarray, layer_idx: int, num_layers: int,
                      grid: int) -> np.ndarray:
    """取第 layer_idx 层的 selector scores → [grid, grid] float32 numpy 数组。

    Args:
        scores: [total_patches] float32 numpy 数组
        layer_idx: 该层在 multi-scale concat 中的索引 (0-based)
        num_layers: 总层数
        grid: 每层的 patch grid 尺寸
    """
    pp_layer = grid * grid
    start = layer_idx * pp_layer
    end   = start + pp_layer
    return scores[start:end].reshape(grid, grid)


def _draw_bbox(ax: plt.Axes, bboxes: list, linewidth: float = 2.0):
    """在 cell 上叠加 GQA bbox 绿色矩形框。

    Args:
        ax: matplotlib Axes
        bboxes: list of [x1, y1, x2, y2] in CLIP 224×224 pixel coords（已缩放）。
    """
    for bx1, by1, bx2, by2 in bboxes:
        rect = mpatches.Rectangle(
            (bx1, by1), bx2 - bx1, by2 - by1,
            linewidth=linewidth,
            edgecolor="#00ff00",
            facecolor="none",
            linestyle="-",
        )
        ax.add_patch(rect)


# ---- 第一列：原图 cell ----

def _draw_image_cell(ax: plt.Axes, image: np.ndarray, grid: int,
                     patch_size: int, bboxes: list = None):
    """原图 + 网格线 + bbox（每行第一列）。

    Args:
        ax: matplotlib Axes
        image: HWC uint8 图像
        grid: patch grid 尺寸
        patch_size: 每个 patch 的像素尺寸
        bboxes: 可选，GQA bbox 列表
    """
    ax.imshow(image, extent=(0, IMAGE_SIZE, IMAGE_SIZE, 0))
    ax.set_xticks([])
    ax.set_yticks([])

    for i in range(grid + 1):
        pos = i * patch_size
        ax.axhline(y=pos, color="white", linewidth=0.5, alpha=0.4)
        ax.axvline(x=pos, color="white", linewidth=0.5, alpha=0.4)

    if bboxes:
        _draw_bbox(ax, bboxes)


# ---- 纯色 mask cell（Stage 2 top-k） ----

def _draw_mask_cell(ax: plt.Axes, layer_mask: np.ndarray, grid: int,
                    patch_size: int):
    """纯色 mask cell：白底 + 灰色网格 + 选中 patch 红色。

    Args:
        ax: matplotlib Axes
        layer_mask: [grid, grid] bool，选中位置
        grid: patch grid 尺寸
        patch_size: 每个 patch 的像素尺寸
    """
    ax.set_facecolor("white")
    ax.set_xlim(0, IMAGE_SIZE)
    ax.set_ylim(0, IMAGE_SIZE)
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
                linewidth=0,
                facecolor="red",
                alpha=0.6,
            )
            ax.add_patch(rect)


# ---- 纯色 score cell（Stage 1 logit heatmap） ----

def _draw_score_cell(ax: plt.Axes, layer_scores: np.ndarray, grid: int,
                     patch_size: int, vmin: float, vmax: float):
    """纯色 score heatmap cell：白底 + 灰色网格 + coolwarm 热力图。

    Args:
        ax: matplotlib Axes
        layer_scores: [grid, grid] float32，原始 selector logit
        grid: patch grid 尺寸
        patch_size: 每个 patch 的像素尺寸
        vmin: 全局最低 score（用于颜色归一化）
        vmax: 全局最高 score（用于颜色归一化）
    """
    ax.set_facecolor("white")
    ax.set_xlim(0, IMAGE_SIZE)
    ax.set_ylim(0, IMAGE_SIZE)
    ax.set_xticks([])
    ax.set_yticks([])

    for i in range(grid + 1):
        pos = i * patch_size
        ax.axhline(y=pos, color="gray", linewidth=0.5, alpha=0.4)
        ax.axvline(x=pos, color="gray", linewidth=0.5, alpha=0.4)

    norm = mcolors.TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)
    cmap = plt.cm.coolwarm

    for r in range(grid):
        for c in range(grid):
            score = float(layer_scores[r, c])
            color = cmap(norm(score))
            rect = mpatches.Rectangle(
                (c * patch_size, r * patch_size),
                patch_size, patch_size,
                linewidth=0,
                facecolor=color,
                alpha=0.8,
            )
            ax.add_patch(rect)


# ---- 行绘制 ----

def _draw_mask_row(axes, row_idx, image, patch_masks, round_idx, bboxes,
                   num_layers, grid, patch_size):
    """绘制一行 mask（Stage 2 top-k）：col 0 = 原图，cols 1..L = 各层 mask。

    Args:
        axes: subplots 数组 [n_rows, num_layers+1]
        row_idx: 当前行索引
        image: HWC uint8 图像
        patch_masks: [rounds, total_patches] boolean
        round_idx: 当前 round 索引
        bboxes: GQA bbox 列表
        num_layers, grid, patch_size: 通用参数
    """
    _draw_image_cell(axes[row_idx, 0], image, grid, patch_size, bboxes)
    for l in range(num_layers):
        ax = axes[row_idx, l + 1]
        layer_mask = _per_layer_mask(patch_masks[round_idx], l, num_layers, grid)
        _draw_mask_cell(ax, layer_mask, grid, patch_size)


def _draw_score_row(axes, row_idx, image, scores_np, bboxes, num_layers,
                    grid, patch_size, vmin, vmax):
    """绘制一行 score 热力图：col 0 = 原图，cols 1..L = 各层 heatmap。

    Args:
        axes: subplots 数组 [n_rows, num_layers+1]
        row_idx: 当前行索引
        image: HWC uint8 图像
        scores_np: [total_patches] float32 numpy 数组
        bboxes: GQA bbox 列表
        num_layers, grid, patch_size, vmin, vmax: 通用参数
    """
    _draw_image_cell(axes[row_idx, 0], image, grid, patch_size, bboxes)
    for l in range(num_layers):
        ax = axes[row_idx, l + 1]
        layer_scores = _per_layer_scores(scores_np, l, num_layers, grid)
        _draw_score_cell(ax, layer_scores, grid, patch_size, vmin, vmax)


# ---- 主入口 ----

def visualize_sparse_patches(
    image_tensor: torch.Tensor,
    patch_masks: torch.Tensor,
    layer_indices: list,
    attr_str: str,
    obj_str: str,
    save_path: str,
    selector_scores: torch.Tensor = None,
    bboxes: list = None,
    # --- 可选的 train 样本 ---
    train_image_tensor: torch.Tensor = None,
    train_selector_scores: torch.Tensor = None,
    train_bboxes: list = None,
    train_attr_str: str = "",
    train_obj_str: str = "",
):
    """生成并保存 sparse patch 选择可视化图。

    布局：每行 = [原图 | L1 | L2 | ... | LL]，patch 用纯色+网格，无底图。

    Args:
        image_tensor: [3, 224, 224] 归一化后的 val 图像张量
        patch_masks: [rounds, total_patches] boolean mask（可选）。
        layer_indices: 特征层索引列表，如 [1, 2, 3, -3, -2, -1]
        attr_str: val 属性名称
        obj_str: val 物体名称
        save_path: 输出图片路径
        selector_scores: [total_patches] float32 selector logits（val 样本）。
        bboxes: val GQA bbox in CLIP 224×224 space.
        train_image_tensor: 可选，train 样本图像
        train_selector_scores: 可选，train 样本 selector scores
        train_bboxes: 可选，train 样本 bbox
        train_attr_str, train_obj_str: 可选，train 样本 GT 标签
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

    # --- 从数据中动态推导 grid 尺寸 ---
    pp_layer = total_patches // num_layers
    grid = int(math.isqrt(pp_layer))
    if grid * grid != pp_layer:
        raise ValueError(
            f"patches per layer ({pp_layer}) 不是完全平方数，"
            f"无法确定 grid 尺寸。total_patches={total_patches}, "
            f"num_layers={num_layers}"
        )
    patch_size = IMAGE_SIZE // grid

    image = _denormalize(image_tensor)

    # --- 覆盖率（仅 mask 模式计算） ---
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
            union = np.zeros((grid, grid), dtype=bool)
            for sb in spatial_bool_per_round:
                intersection = intersection & sb
                union = union | sb
            coverage = intersection.sum() / max(union.sum(), 1)

    # --- 全局 vmin/vmax（train 和 val 共用，保证颜色可比） ---
    all_scores_list = []
    if draw_score:
        all_scores_list.append(selector_scores.detach().cpu().float().numpy())
    if has_train:
        all_scores_list.append(train_selector_scores.detach().cpu().float().numpy())
    if all_scores_list:
        all_scores = np.concatenate(all_scores_list)
        global_vmax = max(abs(all_scores.min()), abs(all_scores.max()))
        global_vmin = -global_vmax if global_vmax > 0 else -1.0
        global_vmax = global_vmax if global_vmax > 0 else 1.0
    else:
        global_vmin, global_vmax = -1.0, 1.0

    # --- 布局：每行 = 1 原图 + L 层 patch ---
    n_cols = num_layers + 1
    mask_rows = rounds if draw_mask else 0
    score_rows = (1 if draw_score else 0) + (1 if has_train else 0)
    n_rows = mask_rows + score_rows
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(2.5 * n_cols, 2.5 * n_rows),
        squeeze=False,
    )

    row_idx = 0
    draw_bboxes_val = bboxes if bboxes else []

    # --- mask 选择行 ---
    if draw_mask:
        for r in range(rounds):
            _draw_mask_row(axes, row_idx + r, image, patch_masks, r,
                           draw_bboxes_val, num_layers, grid, patch_size)
            axes[row_idx + r, 0].set_ylabel(
                f"Round {r + 1}", fontsize=10, fontweight="bold",
                rotation=0, labelpad=20, va="center",
            )
        row_idx += rounds

    # --- train score 热力图行 ---
    if has_train:
        train_image = _denormalize(train_image_tensor)
        train_scores_np = train_selector_scores.detach().cpu().float().numpy()
        train_draw_bboxes = train_bboxes if train_bboxes else []
        _draw_score_row(axes, row_idx, train_image, train_scores_np,
                        train_draw_bboxes, num_layers, grid, patch_size,
                        global_vmin, global_vmax)
        train_label = f"Train: {train_attr_str} {train_obj_str}"
        axes[row_idx, 0].set_ylabel(
            train_label, fontsize=10, fontweight="bold",
            rotation=0, labelpad=20, va="center",
        )
        row_idx += 1

    # --- val score 热力图行 ---
    if draw_score:
        scores_np = selector_scores.detach().cpu().float().numpy()
        _draw_score_row(axes, row_idx, image, scores_np,
                        draw_bboxes_val, num_layers, grid, patch_size,
                        global_vmin, global_vmax)
        val_label = f"Val: {attr_str} {obj_str}"
        axes[row_idx, 0].set_ylabel(
            val_label, fontsize=10, fontweight="bold",
            rotation=0, labelpad=20, va="center",
        )

    # 列标题
    axes[0, 0].set_title("Image", fontsize=11)
    for l in range(num_layers):
        axes[0, l + 1].set_title(f"L{layer_indices[l]}", fontsize=11)

    # 底部文字
    bottom_parts = []
    if has_train:
        bottom_parts.append(f"Train GT: {train_attr_str} {train_obj_str}")
    if draw_score:
        bottom_parts.append(f"Val GT: {attr_str} {obj_str}")
    if draw_mask:
        bottom_parts.append(f"Coverage: {coverage:.1%}")
    if all_scores_list:
        smin = float(all_scores.min())
        smax = float(all_scores.max())
        bottom_parts.append(f"Score (logit): [{smin:.2f}, {smax:.2f}]")
    fig.text(0.5, 0.01, "    |    ".join(bottom_parts),
             ha="center", va="bottom", fontsize=11, family="monospace")

    plt.tight_layout(rect=[0.06, 0.04, 1, 1])
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)