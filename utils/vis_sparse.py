"""SparsePatchSelector 可视化工具。

将每轮 refinement 选中的 patch 叠加到原始图像上，便于对比不同轮次的选择差异。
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
    # img: [3, H, W], normalized
    mean = torch.tensor(CLIP_MEAN, dtype=img.dtype).view(3, 1, 1)
    std  = torch.tensor(CLIP_STD,  dtype=img.dtype).view(3, 1, 1)
    img = img * std + mean
    img = img.clamp(0, 1)
    img = img.permute(1, 2, 0).numpy()  # HWC
    return (img * 255).astype(np.uint8)


def _spatial_mask(mask: torch.Tensor) -> np.ndarray:
    """将 multi-scale mask [294] 聚合到空间维度 [7, 7]。

    294 = 6 layers × 49 spatial positions。
    返回 [7, 7] int，值 0~6 表示该空间位置被选中的 layer 数量。
    """
    # mask shape: [294]
    num_layers = mask.shape[0] // (GRID * GRID)
    # reshape to [num_layers, GRID, GRID]
    spatial = mask.float().view(num_layers, GRID, GRID)
    return spatial.sum(dim=0).int().numpy()  # [7, 7], 0~num_layers


def _draw_patch_overlay(ax: plt.Axes, image: np.ndarray, spatial_counts: np.ndarray,
                        num_layers: int):
    """在图像上绘制网格线和选中 patch 的色块叠加。

    Args:
        ax: matplotlib Axes
        image: HWC uint8 图像
        spatial_counts: [7, 7] int，每个空间位置被选中的 layer 数
        num_layers: 总的 layer 数（用于归一化颜色深度）
    """
    ax.imshow(image)
    ax.set_xticks([])
    ax.set_yticks([])

    # 网格线（白色半透明细线）
    for i in range(GRID + 1):
        pos = i * PATCH_SIZE
        ax.axhline(y=pos, color="white", linewidth=0.8, alpha=0.5)
        ax.axvline(x=pos, color="white", linewidth=0.8, alpha=0.5)

    # 选中 patch 色块叠加
    for r in range(GRID):
        for c in range(GRID):
            count = spatial_counts[r, c]
            if count == 0:
                continue
            # 颜色从黄到红，层数越多越深
            alpha = 0.25 + 0.12 * count  # 0.25~0.97
            rect = mpatches.Rectangle(
                (c * PATCH_SIZE, r * PATCH_SIZE),
                PATCH_SIZE, PATCH_SIZE,
                linewidth=0,
                facecolor="red",
                alpha=alpha,
            )
            ax.add_patch(rect)


def visualize_sparse_patches(
    image_tensor: torch.Tensor,
    patch_masks: torch.Tensor,
    attr_str: str,
    obj_str: str,
    save_path: str,
):
    """生成并保存 sparse patch 选择可视化图。

    Args:
        image_tensor: [3, 224, 224] 归一化后的图像张量
        patch_masks: [rounds, 294] boolean mask
        attr_str: 属性名称字符串
        obj_str: 物体名称字符串
        save_path: 输出图片路径
    """
    rounds = patch_masks.shape[0]
    num_layers = patch_masks.shape[1] // (GRID * GRID)

    image = _denormalize(image_tensor)

    # 计算各轮的空间选中计数
    spatial_masks = [_spatial_mask(patch_masks[r]) for r in range(rounds)]

    # 计算覆盖率：所有轮次交集 / 并集（空间聚合后）
    spatial_bool = [sm > 0 for sm in spatial_masks]  # list of [7,7] bool
    intersection = np.ones((GRID, GRID), dtype=bool)
    union = np.zeros((GRID, GRID), dtype=bool)
    for sb in spatial_bool:
        intersection = intersection & sb
        union = union | sb
    coverage = intersection.sum() / max(union.sum(), 1) if rounds > 1 else 1.0

    # --- 绘图 ---
    fig, axes = plt.subplots(1, rounds, figsize=(4 * rounds, 5))
    if rounds == 1:
        axes = [axes]

    for r, ax in enumerate(axes):
        _draw_patch_overlay(ax, image, spatial_masks[r], num_layers)
        ax.set_title(f"Round {r + 1}", fontsize=12)

    # 底部文字：GT + 覆盖率
    gt_text = f"GT: {attr_str} {obj_str}"
    if rounds > 1:
        cov_text = f"Coverage (|R1∩...∩R{rounds}| / |R1∪...∪R{rounds}|): {coverage:.1%}"
    else:
        cov_text = f"Coverage: {coverage:.1%}"
    fig.text(0.5, 0.02, f"{gt_text}    |    {cov_text}",
             ha="center", va="bottom", fontsize=11,
             family="monospace")

    plt.tight_layout(rect=[0, 0.06, 1, 1])
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)