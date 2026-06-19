"""
============================================================
AttnViz — Portable Attention / Feature Map Visualization
============================================================
Zero-dependency-on-model visualization toolkit.
Only requires: numpy, matplotlib, PIL, cv2.

Can be copied directly into any project that needs to
visualize attention weights or feature maps overlaid on images.

Usage:
    from attnviz import GridCanvas, preset_overlay_grid, split_multiscale

    # Single image + attention overlay per layer
    data = split_multiscale(attn_weights, num_layers=6, patches_per_layer=49)
    preset_overlay_grid("out.pdf", "img.jpg", data,
                         row_labels=["L1",...,"L6"])

    # Per-query attention grid (queries × layers)
    preset_per_query_grid("out.pdf", "img.jpg", query_data,
                           query_labels=["Attr 1", "Obj 1", ...],
                           row_labels=["ViT L2", ...])

Author: QuadDec Team
License: MIT
============================================================
"""
from __future__ import annotations

import os, math
from typing import Optional, List, Union

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from mpl_toolkits.axes_grid1 import make_axes_locatable
import cv2


# ============================================================
#  Config — override before calling presets
# ============================================================
DPI = 300
FMT = "pdf"
ALPHA_OVERLAY = 0.55
CMAP_FEATURE = plt.cm.viridis
CMAP_ATTENTION = plt.cm.inferno
CMAP_OVERLAY = plt.cm.jet

# matplotlib global style
plt.rcParams.update({
    "font.size": 10, "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "text.usetex": False, "axes.titlesize": 11, "axes.labelsize": 10,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "figure.dpi": DPI, "savefig.dpi": DPI,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "savefig.format": FMT, "image.cmap": "viridis",
    "image.interpolation": "bilinear",
})


# ============================================================
#  Data Helpers
# ============================================================
def to_numpy(data) -> np.ndarray:
    """Convert torch.Tensor or anything to numpy float32."""
    try:
        import torch
        if isinstance(data, torch.Tensor):
            return data.detach().cpu().float().numpy()
    except ImportError:
        pass
    return np.asarray(data, dtype=np.float32)


def minmax_norm(arr: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    vmin, vmax = arr.min(), arr.max()
    if vmax - vmin < eps:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr - vmin) / (vmax - vmin + eps)


def ensure_2d(arr: np.ndarray) -> np.ndarray:
    """Turn 1D token vector into nearest square 2D map."""
    if arr.ndim == 1:
        side = int(math.isqrt(arr.shape[0]))
        return arr[:side * side].reshape(side, side)
    return arr


def split_multiscale(data, num_layers: int = 6,
                     patches_per_layer: int = 49) -> list:
    """Split concatenated multiscale tokens into per-layer chunks.

    e.g. 294 tokens (6 layers × 49 patches) → 6 arrays of 49 tokens.
    Returns list of arrays; falls back to [data] if sizes don't match.
    """
    arr = to_numpy(data)
    total = arr.shape[-1]
    if total != num_layers * patches_per_layer:
        return [arr]
    return [arr[..., i * patches_per_layer:(i + 1) * patches_per_layer]
            for i in range(num_layers)]


def load_image(path: str) -> Image.Image:
    return Image.open(path).convert("RGB")


def resize_heatmap(heatmap: np.ndarray, w: int, h: int) -> np.ndarray:
    if heatmap.ndim == 1:
        heatmap = ensure_2d(heatmap)
    return cv2.resize(heatmap.astype(np.float32), (w, h),
                      interpolation=cv2.INTER_CUBIC)


# ============================================================
#  GridCanvas — unified figure + axes manager
# ============================================================
class GridCanvas:
    """Thin wrapper that creates a figure with a grid of axes,
    provides row/column accessors, and handles save/close.
    """
    def __init__(self, nrows: int, ncols: int,
                 figsize_per_cell: tuple = (2.6, 2.5),
                 suptitle: str = "", suptitle_y: float = 1.01,
                 tight_layout_pad: float = 0.3):
        self.nrows = nrows
        self.ncols = ncols
        w, h = figsize_per_cell
        self.fig, self.axes = plt.subplots(
            nrows, ncols, figsize=(w * ncols, h * nrows))
        # Normalize to 2D
        if nrows == 1 and ncols == 1:
            self.axes = np.array([[self.axes]])
        elif nrows == 1:
            self.axes = self.axes[np.newaxis, :]
        elif ncols == 1:
            self.axes = self.axes[:, np.newaxis]
        if suptitle:
            self.fig.suptitle(suptitle, fontsize=11, y=suptitle_y,
                              fontweight="normal")
        self._pad = tight_layout_pad

    def __getitem__(self, key: tuple):
        r, c = key
        return self.axes[r, c]

    def for_each(self, fn):
        """Call fn(ax, row, col) for every cell."""
        for r in range(self.nrows):
            for c in range(self.ncols):
                fn(self.axes[r, c], r, c)

    def hide_unused(self, used: int):
        """Hide axes beyond 'used' cells (flatten order)."""
        flat = self.axes.flatten()
        for i in range(used, len(flat)):
            flat[i].axis("off")

    def set_row_label(self, r: int, label: str, fontsize: int = 8):
        self.axes[r, 0].set_ylabel(label, fontsize=fontsize,
                                    rotation=90, va="center")

    def set_col_title(self, c: int, title: str, fontsize: int = 9, pad: int = 2):
        self.axes[0, c].set_title(title, fontsize=fontsize, pad=pad)

    def save(self, path: str):
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".",
                    exist_ok=True)
        self.fig.tight_layout(pad=self._pad)
        self.fig.savefig(path)
        plt.close(self.fig)

    def close(self):
        plt.close(self.fig)


# ============================================================
#  Render primitives
# ============================================================
def render_heatmap(ax, data: np.ndarray, cmap=CMAP_FEATURE,
                   vmin=None, vmax=None):
    """Plot a 2D heatmap on ax."""
    arr = ensure_2d(to_numpy(data))
    return ax.imshow(arr, cmap=cmap, aspect="equal",
                     interpolation="bilinear", vmin=vmin, vmax=vmax)


def render_overlay(ax, img: Image.Image, weights: np.ndarray,
                   cmap=CMAP_OVERLAY, alpha: float = ALPHA_OVERLAY):
    """Blend attention weights as translucent heatmap over image."""
    arr = to_numpy(weights)
    arr = resize_heatmap(arr, img.width, img.height)
    arr = minmax_norm(arr)
    colormap = cmap(arr)
    heatmap_img = Image.fromarray((colormap[:, :, :3] * 255).astype(np.uint8))
    blended = Image.blend(img, heatmap_img, alpha)
    ax.imshow(blended)


def render_image(ax, img: Image.Image):
    """Show a clean image on ax."""
    ax.imshow(img)


def add_colorbar(fig, ax, im, label: str = "", fontsize: int = 7):
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.05)
    cbar = fig.colorbar(im, cax=cax, orientation="vertical")
    cbar.ax.tick_params(labelsize=fontsize)
    cbar.outline.set_visible(False)
    if label:
        cbar.set_label(label, fontsize=fontsize)
    cbar.locator = ticker.MaxNLocator(5)
    cbar.update_ticks()
    return cbar


# ============================================================
#  Presets — high-level visualization recipes (~25 lines each)
# ============================================================
def preset_feature_grid(save_path: str,
                         data: Union[np.ndarray, list],
                         row_labels: Optional[list] = None,
                         col_labels: Optional[list] = None,
                         title: str = "Feature Maps",
                         cmap=CMAP_FEATURE):
    """Grid of 2D heatmaps. data can be 1D array or per-cell list."""
    if isinstance(data, list):
        cells = data
    else:
        cells = [data]

    n = len(cells)
    ncols = min(n, 3)
    nrows = math.ceil(n / ncols)

    canvas = GridCanvas(nrows, ncols, figsize_per_cell=(5.0, 4.5),
                        suptitle=title, tight_layout_pad=0.8)

    # Shared color scale
    all_vals = np.concatenate([to_numpy(c).flatten() for c in cells])
    vmin, vmax = all_vals.min(), all_vals.max()

    for i in range(n):
        r, c = divmod(i, ncols)
        ax = canvas[r, c]
        ax.axis("off")
        render_heatmap(ax, cells[i], cmap=cmap, vmin=vmin, vmax=vmax)
        if col_labels and i < len(col_labels):
            ax.set_title(col_labels[i], fontsize=9, pad=2)

    if row_labels:
        for r in range(nrows):
            canvas.set_row_label(r, row_labels[r] if r < len(row_labels) else "")
    canvas.hide_unused(n)
    canvas.save(save_path)


def preset_overlay_grid(save_path: str,
                         img_path: str,
                         data: Union[np.ndarray, list],
                         row_labels: Optional[list] = None,
                         title: str = "Attention Overlay",
                         cmap=CMAP_OVERLAY,
                         alpha: float = ALPHA_OVERLAY):
    """Overlay each cell's attention weight onto the image, one row per cell."""
    if isinstance(data, list):
        cells = data
    else:
        cells = [data]

    img = load_image(img_path)
    n = len(cells)

    canvas = GridCanvas(n, 2, figsize_per_cell=(4.5, 4.2),
                        suptitle=title, tight_layout_pad=0.5)

    for i in range(n):
        # Left: image
        ax_img = canvas[i, 0]
        render_image(ax_img, img)
        ax_img.axis("off")
        if i == 0:
            ax_img.set_title("Input Image", fontsize=9, pad=4)

        # Right: overlay
        ax_over = canvas[i, 1]
        render_overlay(ax_over, img, cells[i], cmap=cmap, alpha=alpha)
        ax_over.axis("off")
        if row_labels and i < len(row_labels):
            ax_over.set_title(row_labels[i], fontsize=9, pad=4)

    canvas.save(save_path)


def preset_comprehensive_grid(save_path: str,
                               img_path: str,
                               feat_data: Union[np.ndarray, list, None] = None,
                               attn_data: Union[np.ndarray, list, None] = None,
                               row_labels: Optional[list] = None,
                               title: str = "",
                               alpha: float = ALPHA_OVERLAY):
    """Three-column view per row: (a) Image | (b) Feature Map | (c) Attention Overlay."""
    if isinstance(feat_data, list):
        feat_cells = feat_data
    elif feat_data is not None:
        feat_cells = [feat_data]
    else:
        feat_cells = []

    if isinstance(attn_data, list):
        attn_cells = attn_data
    elif attn_data is not None:
        attn_cells = [attn_data]
    else:
        attn_cells = []

    n = max(len(feat_cells), len(attn_cells), 1)
    img = load_image(img_path)

    canvas = GridCanvas(n, 3, figsize_per_cell=(4.33, 4.0),
                        suptitle=title if title else None,
                        suptitle_y=0.01, tight_layout_pad=1.0)

    for i in range(n):
        # (a) image
        ax_a = canvas[i, 0]
        render_image(ax_a, img)
        ax_a.axis("off")
        if i == 0:
            ax_a.set_title("(a) Input Image", fontsize=10, pad=6)

        # (b) feature map
        ax_b = canvas[i, 1]
        ax_b.axis("off")
        if i < len(feat_cells) and feat_cells[i] is not None:
            fmap = ensure_2d(to_numpy(feat_cells[i]))
            fmap_r = resize_heatmap(fmap, img.width, img.height)
            im = ax_b.imshow(fmap_r, cmap=CMAP_FEATURE, interpolation="bilinear")
            if i == 0:
                ax_b.set_title("(b) Feature Map", fontsize=10, pad=6)
            add_colorbar(canvas.fig, ax_b, im, fontsize=6)
        else:
            ax_b.text(0.5, 0.5, "N/A", ha="center", va="center",
                     transform=ax_b.transAxes, fontsize=10)

        # (c) attention overlay
        ax_c = canvas[i, 2]
        ax_c.axis("off")
        if i < len(attn_cells) and attn_cells[i] is not None:
            render_overlay(ax_c, img, attn_cells[i], cmap=CMAP_OVERLAY, alpha=alpha)
            if i == 0:
                ax_c.set_title("(c) Attention Overlay", fontsize=10, pad=6)
        else:
            ax_c.text(0.5, 0.5, "N/A", ha="center", va="center",
                     transform=ax_c.transAxes, fontsize=10)

        if row_labels and i < len(row_labels):
            canvas.set_row_label(i, row_labels[i], fontsize=9)

    canvas.save(save_path)


def preset_per_query_grid(save_path: str,
                           img_path: str,
                           query_data: Union[np.ndarray, list],
                           query_labels: Optional[list] = None,
                           row_labels: Optional[list] = None,
                           title: str = "Per-Query Attention",
                           cmap=CMAP_OVERLAY,
                           alpha: float = ALPHA_OVERLAY):
    """Grid of query × (row_label) attention over image.
    
    query_data: list of list-of-arrays. Outer list = queries, inner list = rows (e.g. ViT layers).
    """
    img = load_image(img_path)
    if isinstance(query_data, np.ndarray):
        query_data = [query_data]

    n_queries = len(query_data)

    # Determine nrows from first query's data
    first = query_data[0]
    if isinstance(first, list):
        nrows = len(first)
    else:
        nrows = 1
        query_data = [[qd] for qd in query_data]

    # Limit to 60 queries max
    max_show = min(n_queries, 60)
    step = max(1, n_queries // max_show)
    selected = query_data[::step][:max_show]
    n_show = len(selected)

    canvas = GridCanvas(nrows, n_show, figsize_per_cell=(2.6, 2.5),
                        suptitle=title, tight_layout_pad=0.2)

    for qi in range(n_show):
        q_cells = selected[qi]
        for ri in range(nrows):
            ax = canvas[ri, qi]
            ax.axis("off")
            cell = q_cells[ri] if ri < len(q_cells) else None
            if cell is not None:
                render_overlay(ax, img, cell, cmap=cmap, alpha=alpha)
            if ri == 0 and query_labels:
                orig_idx = qi * step
                if orig_idx < len(query_labels):
                    ax.set_title(query_labels[orig_idx], fontsize=7, pad=1)
        if row_labels and ri < len(row_labels):
            canvas.set_row_label(ri, row_labels[ri], fontsize=7)

    canvas.save(save_path)


def preset_histograms(save_path: str,
                       data_list: list,
                       labels: Optional[list] = None,
                       title: str = "Attention Weight Distribution",
                       bins: int = 50):
    """Histograms of attention weight distributions."""
    n = len(data_list)
    ncols = min(n, 4)
    nrows = math.ceil(n / ncols)

    canvas = GridCanvas(nrows, ncols, figsize_per_cell=(4.0, 3.0),
                        suptitle=title, tight_layout_pad=1.0)

    flat = canvas.axes.flatten()
    for i in range(n):
        ax = flat[i]
        arr = to_numpy(data_list[i]).flatten()
        arr = arr[arr > 1e-6]  # filter near-zero
        ax.hist(arr, bins=bins, density=True, alpha=0.7, color="steelblue",
                edgecolor="white", linewidth=0.3)
        ax.set_xlabel("Weight", fontsize=8)
        ax.set_ylabel("Density", fontsize=8)
        lbl = labels[i] if labels and i < len(labels) else f"#{i+1}"
        ax.set_title(lbl, fontsize=9, pad=4)
        ax.tick_params(labelsize=7)
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)

    for j in range(n, len(flat)):
        flat[j].axis("off")

    canvas.save(save_path)


# ============================================================
#  Compatibility aliases (backward compat with old visualizer)
# ============================================================
def overlay_heatmap(img: Image.Image, attn: np.ndarray,
                    cmap=CMAP_OVERLAY, alpha: float = ALPHA_OVERLAY) -> Image.Image:
    """Return blended PIL Image (used by old visualizer.py compat functions)."""
    arr = resize_heatmap(to_numpy(attn), img.width, img.height)
    arr = minmax_norm(arr)
    colormap = cmap(arr)
    heatmap_img = Image.fromarray((colormap[:, :, :3] * 255).astype(np.uint8))
    return Image.blend(img, heatmap_img, alpha)