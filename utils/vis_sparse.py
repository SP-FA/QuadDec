"""SparsePatchSelector 可视化工具。

将每轮 refinement、每层特征图的 patch 选择叠加到原始图像上。
布局：每行最左侧为 VG 原图 + C-GQA 原图（带 GT bbox），右侧为各层的纯色 patch + 网格（无底图）。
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

try:
    from PIL import Image
except ImportError:
    Image = None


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
#  GT bbox 绘制：取并集（所有框的最小外接矩形）
# ---------------------------------------------------------------------------

BBOX_COLOR = "#00ff00"
BBOX_LW = 2.0


def _union_bbox(bboxes: list):
    """计算 bboxes 的并集（最小外接矩形）。

    Returns:
        (x1, y1, x2, y2) 或 None。
    """
    if not bboxes:
        return None
    return (
        min(b[0] for b in bboxes),
        min(b[1] for b in bboxes),
        max(b[2] for b in bboxes),
        max(b[3] for b in bboxes),
    )


def _draw_bbox_union(ax: plt.Axes, bboxes: list, linewidth: float = BBOX_LW):
    """在 axes 上画出所有 bbox 的并集（单个绿色矩形）。"""
    u = _union_bbox(bboxes)
    if u is None:
        return
    rect = mpatches.Rectangle(
        (u[0], u[1]), u[2] - u[0], u[3] - u[1],
        linewidth=linewidth, edgecolor=BBOX_COLOR,
        facecolor="none", linestyle="-",
    )
    ax.add_patch(rect)


# ---------------------------------------------------------------------------
#  图像 Cell（CLIP 224x224 + 网格 + GT 并集）
# ---------------------------------------------------------------------------

def _draw_image_cell(ax: plt.Axes, image: np.ndarray, grid: int,
                     patch_size: int, bboxes: list = None,
                     title: str = "CLIP Image", show_grid: bool = True):
    """CLIP 预处理后的 224×224 图像 + 网格线 + GT bbox 并集。

    Args:
        bboxes: list of [x1, y1, x2, y2] in CLIP 224×224 pixel coords。
    """
    ax.imshow(image, extent=(0, IMAGE_SIZE, IMAGE_SIZE, 0))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=11)

    if show_grid:
        for i in range(grid + 1):
            pos = i * patch_size
            ax.axhline(y=pos, color="white", linewidth=0.5, alpha=0.4)
            ax.axvline(x=pos, color="white", linewidth=0.5, alpha=0.4)

    if bboxes:
        _draw_bbox_union(ax, bboxes)


# ---------------------------------------------------------------------------
#  VG 原图 Cell
# ---------------------------------------------------------------------------

def _draw_vg_cell(ax: plt.Axes, vg_image_path, vg_bboxes: list,
                  vg_dims: tuple, title: str = "VG Original"):
    """VG 原始大图 + GT bbox 并集。

    Args:
        vg_image_path: VG 原图文件路径，None 时显示占位符。
        vg_bboxes: list of [x1, y1, x2, y2] in VG 原始像素坐标。
        vg_dims: (w, h) VG 原图宽高。
    """
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=11)

    if vg_image_path is None or Image is None:
        # 占位符
        ax.set_facecolor("0.85")
        ax.set_xlim(0, 224)
        ax.set_ylim(224, 0)
        ax.text(112, 112, "N/A", ha="center", va="center",
                fontsize=14, color="gray", fontweight="bold")
        return

    try:
        img = Image.open(vg_image_path).convert("RGB")
    except Exception:
        ax.set_facecolor("0.85")
        ax.set_xlim(0, 224)
        ax.set_ylim(224, 0)
        ax.text(112, 112, "ERR", ha="center", va="center",
                fontsize=14, color="red", fontweight="bold")
        return

    w, h = vg_dims
    ax.imshow(np.array(img), extent=(0, w, h, 0))
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)

    if vg_bboxes:
        _draw_bbox_union(ax, vg_bboxes)


# ---------------------------------------------------------------------------
#  C-GQA 原始 Crop Cell
# ---------------------------------------------------------------------------

def _draw_raw_crop_cell(ax: plt.Axes, crop_image_path: str,
                        crop_bboxes: list, crop_dims: tuple,
                        title: str = "C-GQA Raw"):
    """C-GQA 原始 crop 图像（CLIP 预处理前）+ GT bbox 并集。

    Args:
        crop_image_path: C-GQA 图像文件路径。
        crop_bboxes: list of [x1, y1, x2, y2] in crop 像素坐标。
        crop_dims: (w, h) 原始 crop 宽高。
    """
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=11)

    if Image is None:
        ax.set_facecolor("0.85")
        ax.set_xlim(0, 224)
        ax.set_ylim(224, 0)
        ax.text(112, 112, "N/A", ha="center", va="center",
                fontsize=14, color="gray", fontweight="bold")
        return

    if not os.path.exists(crop_image_path):
        ax.set_facecolor("0.85")
        ax.set_xlim(0, 224)
        ax.set_ylim(224, 0)
        ax.text(112, 112, "MISSING", ha="center", va="center",
                fontsize=12, color="red", fontweight="bold")
        return

    try:
        img = Image.open(crop_image_path).convert("RGB")
    except Exception:
        ax.set_facecolor("0.85")
        ax.set_xlim(0, 224)
        ax.set_ylim(224, 0)
        ax.text(112, 112, "ERR", ha="center", va="center",
                fontsize=14, color="red", fontweight="bold")
        return

    w, h = crop_dims
    ax.imshow(np.array(img), extent=(0, w, h, 0))
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)

    if crop_bboxes:
        _draw_bbox_union(ax, crop_bboxes)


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
#  行绘制（适配新的 3 图像列 + L 层布局）
# ---------------------------------------------------------------------------

# 前 3 列索引
COL_VG = 0
COL_CROP = 1
COL_CLIP = 2


def _draw_mask_row(axes, row_idx, image, patch_masks, round_idx,
                   clip_bboxes, vg_path, vg_bboxes, vg_dims,
                   crop_path, crop_bboxes, crop_dims,
                   num_layers, grid, patch_size):
    # Col 0: VG 原图
    _draw_vg_cell(axes[row_idx, COL_VG], vg_path, vg_bboxes, vg_dims)
    # Col 1: C-GQA 原图
    _draw_raw_crop_cell(axes[row_idx, COL_CROP], crop_path, crop_bboxes, crop_dims)
    # Col 2: CLIP 图像
    _draw_image_cell(axes[row_idx, COL_CLIP], image, grid, patch_size, clip_bboxes)
    # Cols 3+: layer masks
    for l in range(num_layers):
        layer_mask = _per_layer_mask(patch_masks[round_idx], l, num_layers, grid)
        _draw_mask_cell(axes[row_idx, COL_CLIP + 1 + l], layer_mask, grid, patch_size)


def _draw_score_row(axes, row_idx, image, scores_np,
                    clip_bboxes, vg_path, vg_bboxes, vg_dims,
                    crop_path, crop_bboxes, crop_dims,
                    num_layers, grid, patch_size):
    # Col 0: VG 原图
    _draw_vg_cell(axes[row_idx, COL_VG], vg_path, vg_bboxes, vg_dims)
    # Col 1: C-GQA 原图
    _draw_raw_crop_cell(axes[row_idx, COL_CROP], crop_path, crop_bboxes, crop_dims)
    # Col 2: CLIP 图像
    _draw_image_cell(axes[row_idx, COL_CLIP], image, grid, patch_size, clip_bboxes)
    # Cols 3+: layer heatmaps
    for l in range(num_layers):
        layer_scores = _per_layer_scores(scores_np, l, num_layers, grid)
        _draw_score_cell(axes[row_idx, COL_CLIP + 1 + l], layer_scores, grid, patch_size)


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
    bboxes: list = None,
    # --- VG 原图 + C-GQA 原图 ---
    vg_image_path: str = None,
    vg_bboxes: list = None,
    vg_dims: tuple = None,
    crop_image_path: str = None,
    crop_bboxes: list = None,
    crop_dims: tuple = None,
    # --- 可选的 train 样本 ---
    train_image_tensor: torch.Tensor = None,
    train_selector_scores: torch.Tensor = None,
    train_bboxes: list = None,
    train_vg_image_path: str = None,
    train_vg_bboxes: list = None,
    train_vg_dims: tuple = None,
    train_crop_image_path: str = None,
    train_crop_bboxes: list = None,
    train_crop_dims: tuple = None,
    train_attr_str: str = "",
    train_obj_str: str = "",
):
    """生成并保存 sparse patch 选择可视化图。

    布局：
      Col 0: VG 原图 + GT 框
      Col 1: C-GQA 原图 + GT 框
      Col 2: CLIP 预处理图 + GT 框 + 网格
      Col 3..: 各层 patch 选择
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

    # ---- 默认值 ----
    clip_bboxes_val = bboxes if bboxes else []
    vg_path_val = vg_image_path
    vg_bb_val = vg_bboxes if vg_bboxes else []
    vg_dim_val = vg_dims if vg_dims else (224, 224)
    crop_path_val = crop_image_path or ""
    crop_bb_val = crop_bboxes if crop_bboxes else []
    crop_dim_val = crop_dims if crop_dims else (224, 224)

    clip_bboxes_train = train_bboxes if train_bboxes else []
    vg_path_train = train_vg_image_path
    vg_bb_train = train_vg_bboxes if train_vg_bboxes else []
    vg_dim_train = train_vg_dims if train_vg_dims else (224, 224)
    crop_path_train = train_crop_image_path or ""
    crop_bb_train = train_crop_bboxes if train_crop_bboxes else []
    crop_dim_train = train_crop_dims if train_crop_dims else (224, 224)

    # ---- 布局：前 3 列 = 图像，后 L 列 = 层 patch ----
    n_cols = num_layers + 3
    mask_rows = rounds if draw_mask else 0
    score_rows = (1 if draw_score else 0) + (1 if has_train else 0)
    n_rows = mask_rows + score_rows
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
                clip_bboxes_val, vg_path_val, vg_bb_val, vg_dim_val,
                crop_path_val, crop_bb_val, crop_dim_val,
                num_layers, grid, patch_size,
            )
            axes[row_idx + r, 0].set_ylabel(
                f"Round {r + 1}", fontsize=10, fontweight="bold",
                rotation=0, labelpad=20, va="center",
            )
        row_idx += rounds

    # ---- train score 行 ----
    if has_train:
        train_image = _denormalize(train_image_tensor)
        train_scores_np = train_selector_scores.detach().cpu().float().numpy()
        _draw_score_row(
            axes, row_idx, train_image, train_scores_np,
            clip_bboxes_train, vg_path_train, vg_bb_train, vg_dim_train,
            crop_path_train, crop_bb_train, crop_dim_train,
            num_layers, grid, patch_size,
        )
        row_idx += 1

    # ---- val score 行 ----
    if draw_score:
        scores_np = selector_scores.detach().cpu().float().numpy()
        _draw_score_row(
            axes, row_idx, image, scores_np,
            clip_bboxes_val, vg_path_val, vg_bb_val, vg_dim_val,
            crop_path_val, crop_bb_val, crop_dim_val,
            num_layers, grid, patch_size,
        )

    # ---- 列标题（仅第 0 行设置） ----
    axes[0, COL_VG].set_title("VG Original", fontsize=11)
    axes[0, COL_CROP].set_title("C-GQA Raw", fontsize=11)
    axes[0, COL_CLIP].set_title("CLIP Image", fontsize=11)
    for l in range(num_layers):
        axes[0, COL_CLIP + 1 + l].set_title(f"L{layer_indices[l]}", fontsize=11)

    # ---- 底部文字 ----
    bottom_parts = []
    if has_train:
        bottom_parts.append(f"Train GT: {train_attr_str} {train_obj_str}")
    if draw_score:
        bottom_parts.append(f"Val GT: {attr_str} {obj_str}")
    if draw_mask:
        bottom_parts.append(f"Coverage: {coverage:.1%}")
    if draw_score:
        smin = float(scores_np.min())
        smax = float(scores_np.max())
        bottom_parts.append(f"Score: [{smin:.2f}, {smax:.2f}]")
    fig.text(0.5, 0.01, "    |    ".join(bottom_parts),
             ha="center", va="bottom", fontsize=11, family="monospace")

    plt.tight_layout(rect=[0.06, 0.04, 1, 1])
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)