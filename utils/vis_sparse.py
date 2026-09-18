"""SparsePatchSelector 可视化工具。

将每轮 refinement、每层特征图的 patch 选择叠加到原始图像上，
布局为 L 层（行）× R 轮（列）的网格。
"""
from __future__ import annotations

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

# ViT-B/32: 224×224 输入 → 7×7 patch grid
GRID = 7
PATCH_SIZE = 224 // GRID  # 32


def _denormalize(img: torch.Tensor) -> np.ndarray:
    """反归一化 CLIP 预处理后的图像张量 → HWC uint8 numpy 数组。"""
    img = img.detach().cpu().float().clone()
    mean = torch.tensor(CLIP_MEAN, dtype=img.dtype).view(3, 1, 1)
    std  = torch.tensor(CLIP_STD,  dtype=img.dtype).view(3, 1, 1)
    img = img * std + mean
    img = img.clamp(0, 1)
    img = img.permute(1, 2, 0).numpy()  # HWC
    return (img * 255).astype(np.uint8)


def _per_layer_mask(mask: torch.Tensor, layer_idx: int, num_layers: int) -> np.ndarray:
    """取第 layer_idx 层的空间 mask → [7, 7] bool。

    Args:
        mask: [294] boolean，294 = num_layers × 49
        layer_idx: 该层在 multi-scale concat 中的索引 (0-based)
        num_layers: 总层数
    """
    start = layer_idx * GRID * GRID
    end   = start + GRID * GRID
    return mask[start:end].view(GRID, GRID).bool().numpy()


def _draw_cell(ax: plt.Axes, image: np.ndarray, layer_mask: np.ndarray):
    """在单个 cell 上绘制原图 + 网格线 + 选中 patch 高亮。

    Args:
        ax: matplotlib Axes
        image: HWC uint8 图像
        layer_mask: [7, 7] boolean，该层该轮选中的空间位置
    """
    ax.imshow(image)
    ax.set_xticks([])
    ax.set_yticks([])

    # 网格线
    for i in range(GRID + 1):
        pos = i * PATCH_SIZE
        ax.axhline(y=pos, color="white", linewidth=0.5, alpha=0.4)
        ax.axvline(x=pos, color="white", linewidth=0.5, alpha=0.4)

    # 选中 patch 红色半透明叠加
    for r in range(GRID):
        for c in range(GRID):
            if not layer_mask[r, c]:
                continue
            rect = mpatches.Rectangle(
                (c * PATCH_SIZE, r * PATCH_SIZE),
                PATCH_SIZE, PATCH_SIZE,
                linewidth=0,
                facecolor="red",
                alpha=0.4,
            )
            ax.add_patch(rect)


def visualize_sparse_patches(
    image_tensor: torch.Tensor,
    patch_masks: torch.Tensor,
    layer_indices: list,
    attr_str: str,
    obj_str: str,
    save_path: str,
):
    """生成并保存 sparse patch 选择可视化图。

    Args:
        image_tensor: [3, 224, 224] 归一化后的图像张量
        patch_masks: [rounds, 294] boolean mask
        layer_indices: 特征层索引列表，如 [1, 2, 3, -3, -2, -1]
        attr_str: 属性名称
        obj_str: 物体名称
        save_path: 输出图片路径
    """
    rounds = patch_masks.shape[0]
    num_layers = patch_masks.shape[1] // (GRID * GRID)

    image = _denormalize(image_tensor)

    # --- 覆盖率：所有轮次交集/并集（空间聚合后，任意 layer 选中即算） ---
    spatial_bool_per_round = []
    for r in range(rounds):
        agg = np.zeros((GRID, GRID), dtype=bool)
        for l in range(num_layers):
            agg = agg | _per_layer_mask(patch_masks[r], l, num_layers)
        spatial_bool_per_round.append(agg)

    if rounds > 1:
        intersection = np.ones((GRID, GRID), dtype=bool)
        union = np.zeros((GRID, GRID), dtype=bool)
        for sb in spatial_bool_per_round:
            intersection = intersection & sb
            union = union | sb
        coverage = intersection.sum() / max(union.sum(), 1)
    else:
        coverage = 1.0

    # --- 绘图：L 行 × R 列 ---
    fig, axes = plt.subplots(
        num_layers, rounds,
        figsize=(2.5 * rounds, 2.5 * num_layers),
        squeeze=False,
    )

    for l in range(num_layers):
        for r in range(rounds):
            ax = axes[l, r]
            layer_mask = _per_layer_mask(patch_masks[r], l, num_layers)
            _draw_cell(ax, image, layer_mask)

        # 行标签：左侧标注层索引
        layer_label = f"L{layer_indices[l]}"
        axes[l, 0].set_ylabel(
            layer_label, fontsize=10, fontweight="bold",
            rotation=0, labelpad=20, va="center",
        )

    # 列标题
    for r in range(rounds):
        axes[0, r].set_title(f"Round {r + 1}", fontsize=11)

    # 底部文字：GT + 覆盖率
    gt_text = f"GT: {attr_str} {obj_str}"
    if rounds > 1:
        cov_text = f"Coverage (|R1∩...∩R{rounds}| / |R1∪...∪R{rounds}|): {coverage:.1%}"
    else:
        cov_text = f"Coverage: {coverage:.1%}"
    fig.text(0.5, 0.01, f"{gt_text}    |    {cov_text}",
             ha="center", va="bottom", fontsize=11, family="monospace")

    plt.tight_layout(rect=[0.08, 0.04, 1, 1])
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)