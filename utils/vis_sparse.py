"""SparsePatchSelector 可视化工具。

将每轮 refinement、每层特征图的 patch 选择叠加到原始图像上，
布局为 L 层（行）× R 轮（列）的网格。

grid 尺寸从数据中动态推导，支持 ViT-B/32 (7×7)、ViT-L/14 (14×14) 等。
"""
from __future__ import annotations

import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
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


def _draw_cell(ax: plt.Axes, image: np.ndarray, layer_mask: np.ndarray,
               grid: int, patch_size: int):
    """在单个 cell 上绘制原图 + 网格线 + 选中 patch 高亮。

    Args:
        ax: matplotlib Axes
        image: HWC uint8 图像
        layer_mask: [grid, grid] boolean，该层该轮选中的空间位置
        grid: patch grid 尺寸
        patch_size: 每个 patch 的像素尺寸
    """
    ax.imshow(image)
    ax.set_xticks([])
    ax.set_yticks([])

    # 网格线
    for i in range(grid + 1):
        pos = i * patch_size
        ax.axhline(y=pos, color="white", linewidth=0.5, alpha=0.4)
        ax.axvline(x=pos, color="white", linewidth=0.5, alpha=0.4)

    # 选中 patch 红色半透明叠加
    for r in range(grid):
        for c in range(grid):
            if not layer_mask[r, c]:
                continue
            rect = mpatches.Rectangle(
                (c * patch_size, r * patch_size),
                patch_size, patch_size,
                linewidth=0,
                facecolor="red",
                alpha=0.4,
            )
            ax.add_patch(rect)


def _draw_score_cell(ax: plt.Axes, image: np.ndarray, layer_scores: np.ndarray,
                     grid: int, patch_size: int):
    """在单个 cell 上绘制原图 + 网格线 + selector scores 热力图叠加。

    热力图使用 RdYlGn 颜色映射：低分→绿，高分→红。
    叠加在原图上，alpha 控制透明度。

    Args:
        ax: matplotlib Axes
        image: HWC uint8 图像
        layer_scores: [grid, grid] float32，sigmoid 后的 score (0~1)
        grid: patch grid 尺寸
        patch_size: 每个 patch 的像素尺寸
    """
    ax.imshow(image)
    ax.set_xticks([])
    ax.set_yticks([])

    # 网格线
    for i in range(grid + 1):
        pos = i * patch_size
        ax.axhline(y=pos, color="white", linewidth=0.5, alpha=0.5)
        ax.axvline(x=pos, color="white", linewidth=0.5, alpha=0.5)

    # 分数热力图：每个 patch cell 叠加对应颜色
    cmap = plt.cm.RdYlGn
    for r in range(grid):
        for c in range(grid):
            score = float(layer_scores[r, c])
            color = cmap(score)  # RGBA
            rect = mpatches.Rectangle(
                (c * patch_size, r * patch_size),
                patch_size, patch_size,
                linewidth=0,
                facecolor=color,
                alpha=0.55,
            )
            ax.add_patch(rect)


def visualize_sparse_patches(
    image_tensor: torch.Tensor,
    patch_masks: torch.Tensor,
    layer_indices: list,
    attr_str: str,
    obj_str: str,
    save_path: str,
    selector_scores: torch.Tensor = None,
):
    """生成并保存 sparse patch 选择可视化图。

    grid 尺寸从 patch_masks 的总 patch 数和 num_layers 自动推导：
    grid = sqrt(total_patches / num_layers)
    ViT-B/32 → 7×7, ViT-L/14 → 14×14.

    Args:
        image_tensor: [3, 224, 224] 归一化后的图像张量
        patch_masks: [rounds, total_patches] boolean mask
        layer_indices: 特征层索引列表，如 [1, 2, 3, -3, -2, -1]
        attr_str: 属性名称
        obj_str: 物体名称
        save_path: 输出图片路径
        selector_scores: [total_patches] float32 原始 selector logits（可选）。
            提供时会在 mask 行下方追加一行 score 热力图，
            对 Stage 1（ratio=1.0, mask 全选）尤其有用。
    """
    rounds = patch_masks.shape[0]
    total_patches = patch_masks.shape[1]
    num_layers = len(layer_indices) if layer_indices else total_patches // (7 * 7)

    # --- 从数据中动态推导 grid 尺寸 ---
    pp_layer = total_patches // num_layers  # patches per layer
    grid = int(math.isqrt(pp_layer))
    if grid * grid != pp_layer:
        raise ValueError(
            f"patches per layer ({pp_layer}) 不是完全平方数，"
            f"无法确定 grid 尺寸。total_patches={total_patches}, "
            f"num_layers={num_layers}"
        )
    patch_size = IMAGE_SIZE // grid

    has_scores = selector_scores is not None

    image = _denormalize(image_tensor)

    # --- 覆盖率：所有轮次交集/并集（空间聚合后，任意 layer 选中即算） ---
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
    else:
        coverage = 1.0

    # --- 布局：mask 行 + 可选的 score 行 ---
    n_rows = rounds + (1 if has_scores else 0)
    fig, axes = plt.subplots(
        n_rows, num_layers,
        figsize=(2.5 * num_layers, 2.5 * n_rows),
        squeeze=False,
    )

    # --- 行 0..rounds-1：mask 可视化 ---
    for r in range(rounds):
        for l in range(num_layers):
            ax = axes[r, l]
            layer_mask = _per_layer_mask(patch_masks[r], l, num_layers, grid)
            _draw_cell(ax, image, layer_mask, grid, patch_size)

        axes[r, 0].set_ylabel(
            f"Round {r + 1}", fontsize=10, fontweight="bold",
            rotation=0, labelpad=20, va="center",
        )

    # --- 最后一行（可选）：selector scores 热力图 ---
    if has_scores:
        scores_np = selector_scores.detach().cpu().float()
        # 对 logits 做 sigmoid 得到 [0,1] 概率（patch 属于前景的置信度）
        scores_np = torch.sigmoid(scores_np).numpy()
        score_row = n_rows - 1
        for l in range(num_layers):
            ax = axes[score_row, l]
            layer_scores = _per_layer_scores(scores_np, l, num_layers, grid)
            _draw_score_cell(ax, image, layer_scores, grid, patch_size)

        axes[score_row, 0].set_ylabel(
            "Scores", fontsize=10, fontweight="bold",
            rotation=0, labelpad=20, va="center",
        )

    # 列标题：层索引
    for l in range(num_layers):
        axes[0, l].set_title(f"L{layer_indices[l]}", fontsize=11)

    # 底部文字：GT + 覆盖率 + score 范围
    gt_text = f"GT: {attr_str} {obj_str}"
    cov_text = f"Coverage: {coverage:.1%}"
    score_range = ""
    if has_scores:
        smin, smax = scores_np.min(), scores_np.max()
        score_range = f"    |    Score: [{smin:.2f}, {smax:.2f}]"
    fig.text(0.5, 0.01, f"{gt_text}    |    {cov_text}{score_range}",
             ha="center", va="bottom", fontsize=11, family="monospace")

    plt.tight_layout(rect=[0.08, 0.04, 1, 1])
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)