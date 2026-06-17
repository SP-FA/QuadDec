"""
============================================================
QuadDec Visualization Toolkit
============================================================
论文级可视化工具：特征图热力图、注意力权重热力图、
文本-图像 token 对应关系可视化。

Author: QuadDec Team
License: MIT
============================================================
"""

import os
import math
from pathlib import Path
from typing import Optional, Tuple, List, Dict, Union

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from matplotlib import cm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from mpl_toolkits.axes_grid1 import make_axes_locatable
import cv2
import torch
import torch.nn.functional as F


# ================================================================
#  全局绘图参数 —— 顶会论文风格
# ================================================================
plt.rcParams.update({
    "font.size": 10,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "text.usetex": False,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "savefig.format": "pdf",
    "image.cmap": "viridis",
    "image.interpolation": "bilinear",
})

# 推荐的高质量 colormap
CMAP_FEATURE = plt.cm.viridis        # 特征图 — 感知均匀
CMAP_ATTENTION = plt.cm.inferno       # 注意力 — 高对比度
CMAP_OVERLAY = plt.cm.jet             # 叠加图 — 经典红蓝
CMAP_DIVERGING = plt.cm.RdBu_r        # 差异图 — 双极

# 可视化输出子目录名
VIS_DIR_NAME = "paper_visualizations"


# ================================================================
#  辅助函数
# ================================================================
def _minmax_norm(tensor: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Min-max 归一化到 [0, 1]"""
    vmin, vmax = tensor.min(), tensor.max()
    if vmax - vmin < eps:
        return np.zeros_like(tensor, dtype=np.float32)
    return (tensor - vmin) / (vmax - vmin + eps)


def _standardize(tensor: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Z-score 标准化"""
    mu, sigma = tensor.mean(), tensor.std()
    if sigma < eps:
        return np.zeros_like(tensor, dtype=np.float32)
    return (tensor - mu) / (sigma + eps)


def _load_image(img_path: str) -> Image.Image:
    """加载图像为 RGB PIL Image"""
    return Image.open(img_path).convert("RGB")


def _resize_heatmap(heatmap: np.ndarray, w: int, h: int) -> np.ndarray:
    """将任意尺寸的 heatmap 双三次插值到 (w, h)"""
    if heatmap.ndim == 1:
        side = int(math.isqrt(heatmap.shape[0]))
        heatmap = heatmap[:side * side].reshape(side, side)
    return cv2.resize(heatmap.astype(np.float32), (w, h),
                       interpolation=cv2.INTER_CUBIC)


def _ensure_square(arr: np.ndarray) -> np.ndarray:
    """将 1D 或 2D 的 map 转为方形 2D"""
    if arr.ndim == 1:
        side = int(math.isqrt(arr.shape[0]))
        return arr[:side * side].reshape(side, side)
    return arr


def _add_colorbar_to_ax(fig, ax, im, label: str = "",
                         fontsize: int = 8, ticks: int = 5):
    """给 ax 添加整齐的 colorbar"""
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.05)
    cbar = fig.colorbar(im, cax=cax, orientation="vertical")
    cbar.ax.tick_params(labelsize=fontsize)
    cbar.outline.set_visible(False)
    if label:
        cbar.set_label(label, fontsize=fontsize)
    # 减少刻度数
    if ticks:
        cbar.locator = ticker.MaxNLocator(ticks)
        cbar.update_ticks()
    return cbar


def _add_scale_bar(ax, length_ratio: float = 0.2,
                   label: str = "", y_offset: float = 0.03):
    """在图像左下角添加 scale bar"""
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    w = xlim[1] - xlim[0]
    h = ylim[1] - ylim[0]
    bar_w = w * length_ratio
    bar_h = h * 0.008
    x0 = xlim[0] + w * 0.05
    y0 = ylim[0] + h * y_offset
    rect = plt.Rectangle((x0, y0), bar_w, bar_h, fc="white", ec="none",
                          alpha=0.9, lw=0)
    ax.add_patch(rect)
    if label:
        ax.text(x0 + bar_w / 2, y0 + bar_h * 5, label, ha="center", va="bottom",
                fontsize=6, color="white", alpha=0.9)


# ================================================================
#  核心：叠加热力图
# ================================================================
def overlay_heatmap(img: Image.Image,
                    attn: np.ndarray,
                    cmap=CMAP_OVERLAY,
                    alpha: float = 0.55) -> Image.Image:
    """
    将注意力 / 特征图作为半透明热力图叠加到原始图像上。

    Parameters
    ----------
    img : PIL Image
        原始图像 (RGB)
    attn : np.ndarray
        注意力或特征图，可以是 1D (tokens) 或 2D (H, W)
    cmap : matplotlib colormap
    alpha : float
        混合透明度，1.0 = 完全热力图，0.0 = 完全原图

    Returns
    -------
    blended : PIL Image
    """
    attn_resized = _resize_heatmap(attn, img.width, img.height)
    attn_norm = _minmax_norm(attn_resized)

    colormap = cmap(attn_norm)  # (H, W, 4)  RGBA
    heatmap_img = Image.fromarray(
        (colormap[:, :, :3] * 255).astype(np.uint8)
    )

    return Image.blend(img, heatmap_img, alpha)


# ================================================================
#  图 1：单张特征图热力图
# ================================================================
def save_feature_map(feature: Union[torch.Tensor, np.ndarray],
                     save_path: str,
                     title: Optional[str] = None,
                     cmap=CMAP_FEATURE):
    """
    保存单张特征图（不带原图叠加）的论文级热力图。

    Parameters
    ----------
    feature : Tensor or ndarray
        (C, H, W) 或 (H, W) 或 (L,)  其中 L 为 token 数
    save_path : str
    title : str, optional
    cmap : matplotlib colormap
    """
    if isinstance(feature, torch.Tensor):
        feature = feature.clone().detach().cpu().float().numpy()

    # 通道平均
    if feature.ndim == 3:
        feature = feature.mean(axis=0)

    feature = _ensure_square(feature)

    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    im = ax.imshow(feature, cmap=cmap, aspect="equal",
                   interpolation="bilinear")
    ax.axis("off")

    if title:
        ax.set_title(title, fontsize=11, pad=6, fontweight="normal")

    _add_colorbar_to_ax(fig, ax, im, label="Activation", fontsize=7)

    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
    fig.savefig(save_path)
    plt.close(fig)


# ================================================================
#  图 2：预测结果 + 注意力叠加图（单图）
# ================================================================
def save_prediction_with_attention(img_path: str,
                                    save_path: str,
                                    attn_map: Optional[np.ndarray] = None,
                                    target_caption: str = "",
                                    pred_caption: str = "",
                                    alpha: float = 0.55,
                                    cmap=CMAP_OVERLAY):
    """
    单张图片预测结果可视化：左侧原图，右侧注意力叠加图。

    Parameters
    ----------
    img_path : str
    save_path : str
    attn_map : ndarray, optional
        注意力图，1D (tokens) 或 2D (H,W)。None 则只显示原图。
    target_caption : str
    pred_caption : str
    alpha : float
    cmap
    """
    img = _load_image(img_path)

    ncols = 2 if attn_map is not None else 1
    fig, axes = plt.subplots(1, ncols, figsize=(4.5 * ncols, 4.2))

    if ncols == 1:
        axes = [axes]
    axes = np.atleast_1d(axes).flatten()

    # 左：原图
    axes[0].imshow(img)
    axes[0].axis("off")
    axes[0].set_title("Input Image", fontsize=10, pad=4)

    # 右：叠加注意力
    if attn_map is not None:
        blended = overlay_heatmap(img, attn_map, cmap=cmap, alpha=alpha)
        axes[1].imshow(blended)
        axes[1].axis("off")
        axes[1].set_title("Attention Overlay", fontsize=10, pad=4)

    # 整体标题
    suptitle = ""
    if target_caption:
        suptitle += f"Target: {target_caption}"
    if pred_caption:
        suptitle += f"  |  Pred: {pred_caption}"
    if suptitle:
        fig.suptitle(suptitle, fontsize=11, y=0.02, fontweight="normal")

    fig.tight_layout(pad=0.5)
    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
    fig.savefig(save_path)
    plt.close(fig)


# ================================================================
#  图 3：多头注意力网格（所有 head）
# ================================================================
def save_multihead_attention(attn_weights: torch.Tensor,
                              img_path: str,
                              save_path: str,
                              token_idx: int = 0,
                              layer_name: str = "",
                              ncols: int = 4,
                              alpha: float = 0.55,
                              cmap=CMAP_OVERLAY):
    """
    保存多头注意力网格图 — 每个 head 的注意力叠加在原图上。

    Parameters
    ----------
    attn_weights : Tensor
        形状 (B, H, Q, K)  其中 K 包含图像 patches + 可能 CLS。
        token_idx 指定用第几个 query token 的注意力。
    img_path : str
    save_path : str
    token_idx : int
        查询 token 索引（0 = CLS 或第一个文本 token）
    layer_name : str
        用于标题（如 "Encoder Layer 2"）
    ncols : int
    alpha : float
    cmap
    """
    img = _load_image(img_path)
    attn = attn_weights.clone().detach().cpu().float()

    # 去 batch 维
    if attn.dim() == 4:   # (B, H, Q, K)
        attn = attn[0]
    num_heads = attn.shape[0]

    nrows = math.ceil(num_heads / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.0 * nrows))
    axes = np.atleast_1d(axes).flatten()

    for h in range(num_heads):
        ax = axes[h]
        ax.axis("off")
        # 取第 token_idx 个 query 对 keys 的注意力
        # keys 通常包含 CLS + patches，我们取 patches 部分（跳过 CLS）
        attn_h = attn[h, token_idx, 1:].numpy()  # 跳过 CLS
        attn_h = _ensure_square(attn_h)
        attn_h = _resize_heatmap(attn_h, img.width, img.height)

        ax.imshow(img)
        ax.imshow(attn_h, cmap=cmap, alpha=alpha)
        ax.set_title(f"Head {h + 1}", fontsize=8, pad=2)

    for j in range(num_heads, len(axes)):
        axes[j].axis("off")

    if layer_name:
        fig.suptitle(f"Multi-Head Attention — {layer_name}",
                     fontsize=11, y=1.01, fontweight="normal")

    fig.tight_layout(pad=0.3)
    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
    fig.savefig(save_path)
    plt.close(fig)


# ================================================================
#  图 4：多层注意力对比（各层 CLS attention）
# ================================================================
def save_layerwise_attention(attn_list: List[torch.Tensor],
                              img_path: str,
                              save_path: str,
                              layer_names: Optional[List[str]] = None,
                              ncols: int = 3,
                              alpha: float = 0.55,
                              cmap=CMAP_OVERLAY):
    """
    保存多层注意力对比图 — 展示各层的 CLS token 注意力变化。

    Parameters
    ----------
    attn_list : list of Tensor
        每层一个注意力 Tensor，形状 (B, H, Q, K) 或 (H, Q, K)
    img_path : str
    save_path : str
    layer_names : list of str, optional
    ncols : int
    alpha : float
    cmap
    """
    img = _load_image(img_path)
    n = len(attn_list)
    nrows = math.ceil(n / ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.0 * nrows))
    axes = np.atleast_1d(axes).flatten()

    for i, attn_raw in enumerate(attn_list):
        ax = axes[i]
        ax.axis("off")

        attn = attn_raw.clone().detach().cpu().float()
        if attn.dim() == 4:
            attn = attn[0]
        if attn.dim() == 3:
            attn = attn.mean(dim=0)  # 平均 head

        # attn: (Q, K)  — 取 CLS (index 0) 对 patches 的注意力
        attn_map = attn[0, 1:].numpy()
        attn_map = _ensure_square(attn_map)
        attn_map = _resize_heatmap(attn_map, img.width, img.height)

        ax.imshow(img)
        ax.imshow(attn_map, cmap=cmap, alpha=alpha)

        label = layer_names[i] if layer_names and i < len(layer_names) else f"Layer {i + 1}"
        ax.set_title(label, fontsize=9, pad=2)

    for j in range(n, len(axes)):
        axes[j].axis("off")

    fig.suptitle("Layer-wise Attention Evolution", fontsize=11, y=1.01,
                 fontweight="normal")
    fig.tight_layout(pad=0.3)
    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
    fig.savefig(save_path)
    plt.close(fig)


# ================================================================
#  图 5：文本 token → 图像 patch 跨模态注意力
# ================================================================
def save_text_patch_attention(attn_weights: torch.Tensor,
                               img_path: str,
                               save_path: str,
                               words: List[str],
                               ncols: int = 5,
                               alpha: float = 0.55,
                               cmap=CMAP_OVERLAY):
    """
    保存文本-图像跨模态注意力图：每个词对图像 patches 的注意力。

    Parameters
    ----------
    attn_weights : Tensor
        形状 (B, H, T, V)  其中 T 是文本 token 数，V 是视觉 token 数。
        从 decoder cross-attention 或 QSF 中获取。
    img_path : str
    save_path : str
    words : list of str
        文本单词列表
    ncols : int
    alpha : float
    cmap
    """
    img = _load_image(img_path)
    attn = attn_weights.clone().detach().cpu().float()

    if attn.dim() == 4:
        attn = attn[0]
    # (H, T, V)  — 平均 head
    attn_avg = attn.mean(dim=0)  # (T, V)

    n_words = min(len(words), attn_avg.shape[0])
    nrows = math.ceil(n_words / ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=(2.8 * ncols, 2.8 * nrows))
    axes = np.atleast_1d(axes).flatten()

    # 计算 V 中有多少是图像 patches（去掉 CLS）
    V = attn_avg.shape[1]
    # 假设 V-1 个是图像 patches
    img_tokens = V - 1 if V > 1 else V

    for w_i in range(n_words):
        ax = axes[w_i]
        ax.axis("off")

        # 第 w_i 个文本 token 对图像 patches 的注意力
        attn_map = attn_avg[w_i, :img_tokens].numpy()
        attn_map = _ensure_square(attn_map)
        attn_map = _resize_heatmap(attn_map, img.width, img.height)

        ax.imshow(img)
        ax.imshow(attn_map, cmap=cmap, alpha=alpha)
        ax.set_title(words[w_i], fontsize=8, pad=1)

    for j in range(n_words, len(axes)):
        axes[j].axis("off")

    fig.suptitle("Text-to-Image Cross-Attention", fontsize=11, y=1.01,
                 fontweight="normal")
    fig.tight_layout(pad=0.2)
    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
    fig.savefig(save_path)
    plt.close(fig)


# ================================================================
#  图 6：QSF 选择 token 对视觉 patches 的注意力
# ================================================================
def save_qsf_selection_attention(vis_attn_weights: torch.Tensor,
                                  img_path: str,
                                  save_path: str,
                                  quadrant_names: List[str] = None,
                                  alpha: float = 0.55,
                                  cmap=CMAP_OVERLAY):
    """
    保存 QSF (Quadrant Selection Fusion) 选择 token 的注意力热力图。

    Parameters
    ----------
    vis_attn_weights : Tensor
        形状 (4B, H, S, V)  其中 S = num_select_tokens。
        4 个 quadrant，每个 batch 被复制 4 份。
    img_path : str
    save_path : str
    quadrant_names : list of str
        4 个 quadrant 的名称，默认 ["Q-branch", "K-branch", "V-branch", "QKV-branch"]
    alpha : float
    cmap
    """
    if quadrant_names is None:
        quadrant_names = ["Q-Branch", "K-Branch", "V-Branch", "QKV-Branch"]

    img = _load_image(img_path)
    attn = vis_attn_weights.clone().detach().cpu().float()

    # attn: (4B, H, S, V) — 取 batch 0 的 4 个 quadrant
    if attn.dim() == 4 and attn.shape[0] >= 4:
        # 假设 B=1，4B=4
        attn = attn[:4]  # (4, H, S, V)
    else:
        # 尝试从 batch 中分离
        total = attn.shape[0]
        num_quadrants = 4
        B = total // num_quadrants
        if B > 0:
            attn = attn[:num_quadrants]  # 取第一个 batch 的 4 个 quadrant

    num_quadrants = attn.shape[0]
    num_heads = attn.shape[1]
    num_select = attn.shape[2]
    V = attn.shape[3]
    img_tokens = V - 1 if V > 1 else V  # 去掉 CLS

    # 每个 quadrant 一行，显示所有 selection token 的平均注意力
    ncols = min(num_select, 5)
    nrows = num_quadrants

    fig, axes = plt.subplots(nrows, ncols, figsize=(2.8 * ncols, 2.8 * nrows))
    if nrows == 1 and ncols == 1:
        axes = np.array([[axes]])
    elif nrows == 1:
        axes = axes[np.newaxis, :]
    elif ncols == 1:
        axes = axes[:, np.newaxis]

    for q in range(num_quadrants):
        for s in range(ncols):
            ax = axes[q, s]
            ax.axis("off")

            if s < num_select:
                # 取第 q 个 quadrant，所有 head 平均，第 s 个 select token
                attn_qs = attn[q].mean(dim=0)[s, :img_tokens].numpy()  # mean over heads
                attn_qs = _ensure_square(attn_qs)
                attn_qs = _resize_heatmap(attn_qs, img.width, img.height)

                ax.imshow(img)
                ax.imshow(attn_qs, cmap=cmap, alpha=alpha)

            if s == 0:
                ax.set_ylabel(quadrant_names[q] if q < len(quadrant_names) else f"Q{q+1}",
                              fontsize=8, rotation=90, va="center")
            if q == 0:
                ax.set_title(f"Token {s + 1}" if s < num_select else "",
                             fontsize=8, pad=2)

    fig.suptitle("QSF: Quadrant Selection Token Attention",
                 fontsize=11, y=1.01, fontweight="normal")
    fig.tight_layout(pad=0.3)
    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
    fig.savefig(save_path)
    plt.close(fig)


# ================================================================
#  图 7：综合大图 (Feature Map + Attention + Overlay)
# ================================================================
def save_comprehensive_view(img_path: str,
                             save_path: str,
                             feature_map: Optional[np.ndarray] = None,
                             attn_map: Optional[np.ndarray] = None,
                             target_caption: str = "",
                             pred_caption: str = "",
                             alpha: float = 0.55):
    """
    论文综合大图：一行三列 —
    (a) 原图 (b) 特征图热力图 (c) 注意力叠加图。

    Parameters
    ----------
    img_path : str
    save_path : str
    feature_map : ndarray, optional
    attn_map : ndarray, optional
    target_caption : str
    pred_caption : str
    alpha : float
    """
    img = _load_image(img_path)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.0))

    # (a) 原图
    axes[0].imshow(img)
    axes[0].axis("off")
    axes[0].set_title("(a) Input Image", fontsize=10, pad=6)

    # (b) 特征图
    if feature_map is not None:
        fmap = np.array(feature_map)
        if fmap.ndim == 3:
            fmap = fmap.mean(axis=0)
        fmap = _ensure_square(fmap)
        fmap_resized = _resize_heatmap(fmap, img.width, img.height)
        im_f = axes[1].imshow(fmap_resized, cmap=CMAP_FEATURE,
                               interpolation="bilinear")
        axes[1].axis("off")
        axes[1].set_title("(b) Feature Map", fontsize=10, pad=6)
        _add_colorbar_to_ax(fig, axes[1], im_f, label="", fontsize=7)
    else:
        axes[1].axis("off")
        axes[1].text(0.5, 0.5, "N/A", ha="center", va="center",
                     transform=axes[1].transAxes, fontsize=10)

    # (c) 注意力叠加
    if attn_map is not None:
        blended = overlay_heatmap(img, attn_map, cmap=CMAP_OVERLAY, alpha=alpha)
        im_a = axes[2].imshow(blended)
        axes[2].axis("off")
        axes[2].set_title("(c) Attention Overlay", fontsize=10, pad=6)
        # 添加 colorbar（用不可见的小图传递 cmap）
        cax = fig.add_axes([0.92, 0.15, 0.01, 0.3])
        norm = plt.Normalize(0, 1)
        sm = plt.cm.ScalarMappable(cmap=CMAP_OVERLAY, norm=norm)
        sm.set_array([])
        cbar = fig.colorbar(sm, cax=cax)
        cbar.ax.tick_params(labelsize=6)
        cbar.outline.set_visible(False)
        cbar.set_label("Attn.", fontsize=7)
    else:
        axes[2].axis("off")
        axes[2].text(0.5, 0.5, "N/A", ha="center", va="center",
                     transform=axes[2].transAxes, fontsize=10)

    # 总标题
    suptitle = ""
    if target_caption:
        suptitle += f"Target: {target_caption}"
    if pred_caption:
        suptitle += f"    Pred: {pred_caption}"
    if suptitle:
        fig.suptitle(suptitle, fontsize=11, y=0.03, fontweight="normal")

    fig.tight_layout(pad=1.0, rect=[0, 0.04, 0.91, 1.0])
    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
    fig.savefig(save_path)
    plt.close(fig)


# ================================================================
#  图 8：注意力权重直方图 + 统计信息
# ================================================================
def save_attention_statistics(attn_list: List[torch.Tensor],
                               save_path: str,
                               labels: Optional[List[str]] = None):
    """
    保存注意力权重的分布直方图，便于分析稀疏性。

    Parameters
    ----------
    attn_list : list of Tensor
    save_path : str
    labels : list of str, optional
    """
    n = len(attn_list)
    ncols = min(n, 4)
    nrows = math.ceil(n / ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows))
    axes = np.atleast_1d(axes).flatten()

    for i, attn_raw in enumerate(attn_list):
        ax = axes[i]
        attn = attn_raw.clone().detach().cpu().float().numpy().flatten()
        # 过滤掉接近 0 的值
        attn = attn[attn > 1e-6]

        ax.hist(attn, bins=50, density=True, alpha=0.7, color="steelblue",
                edgecolor="white", linewidth=0.3)
        ax.set_xlabel("Attention Weight", fontsize=8)
        ax.set_ylabel("Density", fontsize=8)
        label = labels[i] if labels and i < len(labels) else f"Layer/Head {i + 1}"
        ax.set_title(label, fontsize=9, pad=4)
        ax.tick_params(labelsize=7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    for j in range(n, len(axes)):
        axes[j].axis("off")

    fig.suptitle("Attention Weight Distribution", fontsize=11, y=1.01,
                 fontweight="normal")
    fig.tight_layout(pad=1.0)
    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
    fig.savefig(save_path)
    plt.close(fig)


# ================================================================
#  图 9：中间层特征图网格（多通道）
# ================================================================
def save_channel_feature_maps(feature: Union[torch.Tensor, np.ndarray],
                               save_path: str,
                               num_channels: int = 16,
                               ncols: int = 4,
                               title: str = "Channel-wise Feature Maps"):
    """
    保存选定的多个通道的特征图。

    Parameters
    ----------
    feature : Tensor or ndarray
        形状 (C, H, W) 或 (B, C, H, W)
    save_path : str
    num_channels : int
        展示的通道数
    ncols : int
    title : str
    """
    if isinstance(feature, torch.Tensor):
        feature = feature.clone().detach().cpu().float().numpy()
    if feature.ndim == 4:
        feature = feature[0]  # 取第一个 batch

    C = feature.shape[0]
    step = max(1, C // num_channels)
    selected = feature[::step][:num_channels]
    n_show = selected.shape[0]

    nrows = math.ceil(n_show / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.5 * ncols, 2.5 * nrows))
    axes = np.atleast_1d(axes).flatten()

    for c in range(n_show):
        ax = axes[c]
        im = ax.imshow(selected[c], cmap=CMAP_FEATURE, aspect="equal",
                        interpolation="bilinear")
        ax.axis("off")
        ax.set_title(f"Ch {c * step + 1}", fontsize=7, pad=1)

    for j in range(n_show, len(axes)):
        axes[j].axis("off")

    fig.suptitle(title, fontsize=11, y=1.01, fontweight="normal")
    fig.tight_layout(pad=0.3)
    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
    fig.savefig(save_path)
    plt.close(fig)


# ================================================================
#  顶层接口：从模型 hook 输出生成全套可视化
# ================================================================
def generate_paper_visualizations(visual_data: Dict,
                                   output_dir: str,
                                   prefix: str = "sample"):
    """
    从模型可视化数据字典生成全套论文级可视化。

    Parameters
    ----------
    visual_data : dict
        包含:
        - img_path: str
        - target_caption: str
        - pred_caption: str
        - feature_map: ndarray, optional — 中间特征图
        - qsf_vis_attn: Tensor, optional — QSF 视觉注意力
        - encoder_attn_list: list of Tensor, optional — encoder 各层 attention
        - decoder_attn_list: list of Tensor, optional — decoder 各层 cross-attention
        - words: list of str, optional — 文本单词
        - text_patch_attn: Tensor, optional — 文本→图像跨模态注意力
    output_dir : str
    prefix : str
        文件名前缀（用于区分不同样本）
    """
    os.makedirs(output_dir, exist_ok=True)

    img_path = visual_data.get("img_path", "")
    if not img_path or not os.path.exists(img_path):
        print(f"[Visualizer] Image not found: {img_path}")
        return

    target = visual_data.get("target_caption", "")
    pred = visual_data.get("pred_caption", "")

    # 1. 特征图热力图
    if "feature_map" in visual_data and visual_data["feature_map"] is not None:
        save_feature_map(
            visual_data["feature_map"],
            os.path.join(output_dir, f"{prefix}_feature_map.pdf"),
            title=f"Feature Map — {target}",
        )

    # 2. 预测 + 注意力叠加
    # 尝试从 decoder 最后一层获取 CLS attention
    attn_for_overlay = None
    if "decoder_attn_list" in visual_data and visual_data["decoder_attn_list"]:
        last_attn = visual_data["decoder_attn_list"][-1]
        if isinstance(last_attn, torch.Tensor):
            attn_t = last_attn.clone().detach().cpu().float()
            if attn_t.dim() == 4:
                attn_t = attn_t[0]
            if attn_t.dim() == 3:
                attn_t = attn_t.mean(dim=0)
            if attn_t.dim() == 2:
                attn_for_overlay = attn_t[0, 1:].numpy()

    if "qsf_vis_attn" in visual_data and visual_data["qsf_vis_attn"] is not None:
        qsf_attn = visual_data["qsf_vis_attn"].clone().detach().cpu().float()
        if qsf_attn.dim() == 4 and qsf_attn.shape[0] >= 4:
            # 取第一个 batch 所有 quadrant，平均 head，平均 select token
            qsf_avg = qsf_attn[:4].mean(dim=1).mean(dim=1)  # (4, V)
            attn_for_overlay = qsf_avg[0, 1:].numpy()

    save_prediction_with_attention(
        img_path,
        os.path.join(output_dir, f"{prefix}_prediction.pdf"),
        attn_map=attn_for_overlay,
        target_caption=target,
        pred_caption=pred,
    )

    # 3. 综合大图
    feature_map_2d = None
    if "feature_map" in visual_data and visual_data["feature_map"] is not None:
        fm = np.array(visual_data["feature_map"])
        if fm.ndim == 3:
            fm = fm.mean(axis=0)
        feature_map_2d = fm

    save_comprehensive_view(
        img_path,
        os.path.join(output_dir, f"{prefix}_comprehensive.pdf"),
        feature_map=feature_map_2d,
        attn_map=attn_for_overlay,
        target_caption=target,
        pred_caption=pred,
    )

    # 4. QSF 选择注意力
    if "qsf_vis_attn" in visual_data and visual_data["qsf_vis_attn"] is not None:
        save_qsf_selection_attention(
            visual_data["qsf_vis_attn"],
            img_path,
            os.path.join(output_dir, f"{prefix}_qsf_selection.pdf"),
        )

    # 5. Encoder 多层注意力
    if "encoder_attn_list" in visual_data and visual_data["encoder_attn_list"]:
        enc_list = visual_data["encoder_attn_list"]
        if len(enc_list) > 0:
            save_layerwise_attention(
                enc_list,
                img_path,
                os.path.join(output_dir, f"{prefix}_encoder_layers.pdf"),
                layer_names=[f"Enc Layer {i + 1}" for i in range(len(enc_list))],
            )

    # 6. Decoder 跨层注意力
    if "decoder_attn_list" in visual_data and visual_data["decoder_attn_list"]:
        dec_list = visual_data["decoder_attn_list"]
        if len(dec_list) > 0:
            save_layerwise_attention(
                dec_list,
                img_path,
                os.path.join(output_dir, f"{prefix}_decoder_layers.pdf"),
                layer_names=[f"Dec Layer {i + 1}" for i in range(len(dec_list))],
            )

    # 7. 文本-图像跨模态注意力
    if ("text_patch_attn" in visual_data
            and visual_data["text_patch_attn"] is not None
            and "words" in visual_data
            and visual_data["words"]):
        save_text_patch_attention(
            visual_data["text_patch_attn"],
            img_path,
            os.path.join(output_dir, f"{prefix}_text_patch.pdf"),
            words=visual_data["words"],
        )

    # 8. 多头注意力（decoder 最后一层）
    if "decoder_attn_list" in visual_data and visual_data["decoder_attn_list"]:
        last_dec = visual_data["decoder_attn_list"][-1]
        if isinstance(last_dec, torch.Tensor) and last_dec.dim() >= 3:
            save_multihead_attention(
                last_dec.unsqueeze(0) if last_dec.dim() == 3 else last_dec,
                img_path,
                os.path.join(output_dir, f"{prefix}_decoder_heads.pdf"),
                layer_name="Decoder (Last Layer)",
            )

    # 9. 注意力统计分布
    all_attns = []
    all_labels = []
    if "encoder_attn_list" in visual_data:
        for i, a in enumerate(visual_data["encoder_attn_list"]):
            if isinstance(a, torch.Tensor):
                all_attns.append(a)
                all_labels.append(f"Enc L{i+1}")
    if "decoder_attn_list" in visual_data:
        for i, a in enumerate(visual_data["decoder_attn_list"]):
            if isinstance(a, torch.Tensor):
                all_attns.append(a)
                all_labels.append(f"Dec L{i+1}")
    if all_attns:
        save_attention_statistics(
            all_attns,
            os.path.join(output_dir, f"{prefix}_attn_stats.pdf"),
            labels=all_labels,
        )

    print(f"[Visualizer] Saved {prefix} visualizations to {output_dir}")


# ================================================================
#  批量可视化入口（用于 evaluate 阶段）
# ================================================================
def generate_all_visualizations(model,
                                 dataloader,
                                 device: torch.device,
                                 output_dir: str,
                                 max_samples: int = 8,
                                 dataset_name: str = ""):
    """
    从 dataloader 中取前 max_samples 个样本，逐张生成全套可视化。

    Parameters
    ----------
    model : nn.Module
        QuadDec 模型（需支持 return_attention=True）
    dataloader : DataLoader
    device : torch.device
    output_dir : str
    max_samples : int
    dataset_name : str
        用于子目录命名
    """
    model.eval()
    vis_dir = os.path.join(output_dir, VIS_DIR_NAME, dataset_name)
    os.makedirs(vis_dir, exist_ok=True)

    sample_count = 0

    for batch in dataloader:
        if sample_count >= max_samples:
            break

        images = batch["images"].to(device)
        texts = batch["texts"].to(device)
        labels = batch["labels"].to(device)
        image_paths = batch.get("image_paths", [])
        captions = batch.get("captions", [])

        B = images.shape[0]
        for j in range(B):
            if sample_count >= max_samples:
                break

            img_path = image_paths[j] if j < len(image_paths) else ""
            if not img_path or not os.path.exists(img_path):
                sample_count += 1
                continue

            target_cap = captions[j] if j < len(captions) else f"Label {labels[j].item()}"

            # Forward with attention
            with torch.no_grad():
                try:
                    # 尝试带 return_attention 的 forward
                    outputs, attn_dict = model(
                        visual_features=images[j:j+1],
                        textual_features=texts[j:j+1],
                        return_attention=True,
                    )
                except TypeError:
                    # Fallback：不带 return_attention
                    outputs, _ = model(
                        visual_features=images[j:j+1],
                        textual_features=texts[j:j+1],
                    )
                    attn_dict = {}

            pred_idx = outputs.argmax(dim=1).item()
            pred_cap = f"Class {pred_idx}"

            # 构建 visual_data
            visual_data = {
                "img_path": img_path,
                "target_caption": target_cap,
                "pred_caption": pred_cap,
                "words": target_cap.split() if target_cap else [],
            }

            # 从 attn_dict 中提取各项
            if attn_dict:
                visual_data["qsf_vis_attn"] = attn_dict.get("qsf_vis_attn")
                visual_data["qsf_txt_attn"] = attn_dict.get("qsf_txt_attn")
                visual_data["encoder_attn_list"] = attn_dict.get("encoder_attn_list", [])
                visual_data["decoder_attn_list"] = attn_dict.get("decoder_attn_list", [])
                visual_data["text_patch_attn"] = attn_dict.get("decoder_attn_list",
                    [None])[-1] if attn_dict.get("decoder_attn_list") else None

            prefix = f"sample_{sample_count:03d}"
            generate_paper_visualizations(visual_data, vis_dir, prefix=prefix)
            sample_count += 1

    print(f"[Visualizer] Generated {sample_count} sample visualizations in {vis_dir}")


# ================================================================
#  向后兼容：保留旧接口
# ================================================================
def visualize_single_attention(attn_weights: torch.Tensor,
                                img_path: str,
                                save_path: str,
                                token_idx: Optional[int] = None,
                                head_idx: Optional[int] = None,
                                layer_idx: Optional[int] = None,
                                alpha: float = 0.5):
    """向后兼容的旧接口"""
    img = _load_image(img_path)
    attn = attn_weights.clone().detach().cpu().float()

    if attn.dim() == 5:
        attn = attn[:, 0, ...]
    elif attn.dim() == 4:
        attn = attn[0, ...]
    elif attn.dim() == 3:
        pass
    elif attn.dim() == 2:
        attn = attn.unsqueeze(0)

    if attn.dim() == 4:
        attn = attn[layer_idx if layer_idx is not None else -1]

    if head_idx is not None:
        attn_map = attn[head_idx, token_idx or 0, 1:].numpy()
    else:
        attn_avg = attn.mean(dim=0)
        attn_map = attn_avg[token_idx or 0, 1:].numpy()

    result = overlay_heatmap(img, attn_map, alpha=alpha)
    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
    result.save(save_path)
    return result


def visualize_multiple_attentions(attn_weights_list: list,
                                   img_path: str,
                                   save_path: str,
                                   layer_indices: Optional[list] = None,
                                   head_indices: Optional[list] = None,
                                   ncols: int = 4,
                                   alpha: float = 0.5):
    """向后兼容的旧接口"""
    img = _load_image(img_path)
    n = len(attn_weights_list)
    nrows = math.ceil(n / ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 4 * nrows))
    axes = np.atleast_1d(axes).flatten()

    for i, ax in enumerate(axes):
        ax.axis("off")
        if i < n:
            attn = attn_weights_list[i].clone().detach().cpu().float()
            if attn.dim() == 3:
                attn = attn.mean(dim=0)
            attn_map = attn[0, 1:].numpy()
            h = w = int(math.isqrt(attn_map.shape[0]))
            attn_map = attn_map[:h * w].reshape(h, w)
            attn_map = _resize_heatmap(attn_map, img.width, img.height)
            ax.imshow(img, alpha=1.0)
            ax.imshow(attn_map, cmap="jet", alpha=alpha)

    for j in range(n, len(axes)):
        axes[j].axis("off")

    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return fig


def visualize_text_patch_attention(attn_weights: torch.Tensor,
                                    img_path: str,
                                    caption: str,
                                    save_path: str,
                                    head_idx: Optional[int] = None,
                                    layer_idx: Optional[int] = None,
                                    ncols: int = 5,
                                    alpha: float = 0.5):
    """向后兼容的旧接口"""
    words = caption.split()
    save_text_patch_attention(attn_weights, img_path, save_path, words,
                               ncols=ncols, alpha=alpha)


def visualize_intermediate_features(feature_maps: dict, save_dir: str):
    """向后兼容的旧接口"""
    os.makedirs(save_dir, exist_ok=True)
    for name, fmap in feature_maps.items():
        save_feature_map(fmap, os.path.join(save_dir, f"feature_{name}.pdf"),
                          title=f"Feature map: {name}")


def visualize_prediction(img_path: str,
                          save_path: str,
                          caption: str,
                          pred_name: Optional[str] = None,
                          attn_map: Optional[np.ndarray] = None,
                          alpha: float = 0.5):
    """向后兼容的旧接口"""
    save_prediction_with_attention(
        img_path, save_path, attn_map=attn_map,
        target_caption=caption, pred_caption=pred_name or "",
        alpha=alpha,
    )


# ================================================================
#  Loss 曲线（从旧 visualizer 保留）
# ================================================================
def plot_loss_history(history, output_dir, is_eval=False):
    """绘制 Loss 曲线并保存"""
    json_path = os.path.join(output_dir, "loss_history.json")
    import json
    with open(json_path, "w") as f:
        json.dump(history, f, indent=4)

    prefix = "val_" if is_eval else ""

    # Total loss
    plt.figure(figsize=(10, 6))
    key = "val_total_loss" if is_eval else "total_loss"
    plt.plot(history[key], label="Total Loss", color="#d62728", linewidth=2)
    plt.title("Total Loss", fontsize=12)
    plt.xlabel("Epoch", fontsize=10)
    plt.ylabel("Loss", fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{prefix}loss_curve_total.pdf"))
    plt.savefig(os.path.join(output_dir, f"{prefix}loss_curve_total.png"))
    plt.close()

    # Component losses
    def valid_key(key):
        if is_eval is False:
            if key == "total_loss" or "val" in key:
                return False
        else:
            if key == "val_total_loss" or "val" not in key:
                return False
        return True

    plt.figure(figsize=(12, 8))
    for key, values in history.items():
        if not valid_key(key):
            continue
        plt.plot(values, label=key, linewidth=1.5)
    plt.title("Component Losses", fontsize=12)
    plt.xlabel("Epoch", fontsize=10)
    plt.ylabel("Loss", fontsize=10)
    plt.yscale("log")
    plt.grid(True, which="both", ls="-", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{prefix}loss_curve_component.pdf"))
    plt.savefig(os.path.join(output_dir, f"{prefix}loss_curve_component.png"))
    plt.close()