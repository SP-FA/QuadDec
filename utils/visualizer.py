"""
============================================================
QuadDec Visualization Adapter
============================================================
Thin adapter between QuadDec model outputs and the portable
attnviz framework. All heavy drawing is delegated to attnviz.

Author: QuadDec Team
License: MIT
============================================================
"""
from __future__ import annotations

import os, math
from typing import Dict, List, Optional

import numpy as np
import torch
from PIL import Image

from utils.attnviz import (
    to_numpy, ensure_2d, split_multiscale,
    load_image, resize_heatmap, minmax_norm,
    overlay_heatmap,  # backward compat
    CMAP_OVERLAY, ALPHA_OVERLAY,
    preset_feature_grid,
    preset_overlay_grid,
    preset_comprehensive_grid,
    preset_per_query_grid,
    preset_histograms,
)

VIS_DIR_NAME = "paper_visualizations"


# ================================================================
#  Model → visual data adapter
# ================================================================
def prepare_visual_data(res: Dict, batch, sample_idx: int = 0,
                         layer_indices: list = None) -> Dict:
    """Convert QuadDec model forward output to a flat dict consumed by generate_visualizations."""
    d = {}

    # image path
    paths = res.get("img_paths", batch.get("image_paths", []))
    d["img_path"] = paths[sample_idx] if isinstance(paths, list) and sample_idx < len(paths) else ""

    # labels
    d["target"] = ""
    for key in ("pair_label", "attr_label", "obj_label"):
        lbl = batch.get(key)
        if lbl is not None and sample_idx < len(lbl):
            d["target"] = f"{key.split('_')[0]}_{lbl[sample_idx].item()}"
            break

    # multiscale info
    if layer_indices is None:
        layer_indices = [1, 2, 3, -3, -2, -1]
    d["num_layers"] = len(layer_indices)
    d["ppl"] = 49  # patches per layer (ViT-B/32)
    d["vit_names"] = _vit_names(layer_indices)

    # feature map (channel-mean)
    feat = res.get("img_feat")
    if feat is not None and isinstance(feat, torch.Tensor):
        d["feature"] = feat[sample_idx].mean(dim=-1).cpu().float().numpy()
    else:
        d["feature"] = None

    # attention
    attn_list = res.get("attention", [])
    if not attn_list:
        d["dec_pooled"] = []
        d["dec_raw"] = None
        return d

    # per-decoder-layer pooled attention
    pooled = []
    for layer_dict in attn_list:
        if not isinstance(layer_dict, dict):
            continue
        parts = []
        for key in ("attn_a", "attn_o"):
            t = layer_dict.get(key)
            if t is not None:
                parts.append(t[sample_idx].mean(dim=0).mean(dim=0))
        if parts:
            pooled.append(torch.stack(parts).mean(dim=0).cpu().float())
    d["dec_pooled"] = pooled

    # raw attention (last decoder layer)
    if attn_list and isinstance(attn_list[-1], dict):
        last = attn_list[-1]
        d["dec_raw"] = {k: last.get(k) for k in ("attn_a", "attn_o", "attn_ed")
                        if last.get(k) is not None}
    else:
        d["dec_raw"] = None

    return d


# ================================================================
#  Visualization generator
# ================================================================
def generate_visualizations(data: Dict, output_dir: str, prefix: str = "sample"):
    """Generate all paper-quality visualizations from visual_data dict."""
    os.makedirs(output_dir, exist_ok=True)

    img_path = data.get("img_path", "")
    if not img_path or not os.path.exists(img_path):
        print(f"[Visualizer] Image not found: {img_path}, skipping")
        return

    target = data.get("target", "")
    nl = data.get("num_layers", 6)
    ppl = data.get("ppl", 49)
    vit_names = data.get("vit_names", [f"VL{i+1}" for i in range(nl)])

    # Build attention overlay vector
    attn_vec = None
    if data.get("dec_pooled"):
        attn_vec = to_numpy(data["dec_pooled"][-1])
    elif data.get("dec_raw"):
        raw = data["dec_raw"]
        a = raw.get("attn_a")
        if a is not None:
            attn_vec = to_numpy(a[0].mean(dim=0).mean(dim=0))

    # Split multiscale if needed
    feat_layers = split_multiscale(data["feature"], nl, ppl) if data["feature"] is not None else None
    attn_layers = split_multiscale(attn_vec, nl, ppl) if attn_vec is not None else None

    # 1. Feature maps
    if feat_layers is not None:
        preset_feature_grid(
            os.path.join(output_dir, f"{prefix}_feature_map.pdf"),
            feat_layers, col_labels=vit_names,
            title=f"Feature Maps — {target}")

    # 2. Prediction overlay
    preset_overlay_grid(
        os.path.join(output_dir, f"{prefix}_prediction.pdf"),
        img_path, attn_layers if attn_layers else [attn_vec] if attn_vec is not None else [np.zeros(ppl)],
        row_labels=vit_names if attn_layers else None,
        title=f"Target: {target}")

    # 3. Comprehensive
    preset_comprehensive_grid(
        os.path.join(output_dir, f"{prefix}_comprehensive.pdf"),
        img_path,
        feat_data=feat_layers,
        attn_data=attn_layers,
        row_labels=vit_names,
        title=f"Target: {target}" if target else "")

    # 4. Decoder layer-wise × ViT layer — concatenate into 2D grid
    if data.get("dec_pooled"):
        dec_pooled = data["dec_pooled"]
        dec_names = [f"Dec L{i+1}" for i in range(len(dec_pooled))]

        # Build (n_dec × n_vit) flat list, then use preset_overlay_grid
        n_dec = len(dec_pooled)
        combined_overlays = []
        combined_labels = []
        for di in range(n_dec):
            layers = split_multiscale(dec_pooled[di], nl, ppl)
            for vi in range(min(len(layers), nl)):
                combined_overlays.append(layers[vi])
                combined_labels.append(f"{dec_names[di]} × {vit_names[vi]}")

        preset_overlay_grid(
            os.path.join(output_dir, f"{prefix}_decoder_layers.pdf"),
            img_path, combined_overlays, row_labels=combined_labels,
            title="Decoder × ViT Layers")

    # 5. Per-query attention
    if data.get("dec_raw"):
        raw = data["dec_raw"]
        a = raw.get("attn_a")

        if a is not None:
            # Build per-query list-of-lists
            a_arr = to_numpy(a[0].mean(dim=0))  # (Q_a, M)
            n_a = a_arr.shape[0]

            o_arr = None
            n_o = 0
            if "attn_o" in raw and raw["attn_o"] is not None:
                o_arr = to_numpy(raw["attn_o"][0].mean(dim=0))
                n_o = o_arr.shape[0]

            ed_arr = None
            n_ed = 0
            if "attn_ed" in raw and raw["attn_ed"] is not None:
                ed_arr = to_numpy(raw["attn_ed"][0].mean(dim=0))
                n_ed = ed_arr.shape[0]

            # Merge and split
            all_q = np.concatenate([x for x in (a_arr, o_arr, ed_arr) if x is not None], axis=0)

            query_labels = []
            query_cells = []
            for i in range(all_q.shape[0]):
                if i < n_a:
                    query_labels.append(f"Attr {i+1}")
                elif i < n_a + n_o:
                    query_labels.append(f"Obj {i - n_a + 1}")
                else:
                    idx = i - n_a - n_o
                    query_labels.append(f"Eps {idx+1}" if idx < 50 else f"Delta {idx - 50 + 1}")
                query_cells.append(split_multiscale(all_q[i], nl, ppl))

            preset_per_query_grid(
                os.path.join(output_dir, f"{prefix}_per_query_attention.pdf"),
                img_path, query_cells,
                query_labels=query_labels, row_labels=vit_names)

    # 6. Histograms
    if data.get("dec_pooled"):
        preset_histograms(
            os.path.join(output_dir, f"{prefix}_attn_stats.pdf"),
            data["dec_pooled"],
            labels=[f"Dec L{i+1}" for i in range(len(data["dec_pooled"]))])

    print(f"[Visualizer] Saved {prefix} visualizations to {output_dir}")


# ================================================================
#  Training-loop entry point
# ================================================================
def generate_training_visualizations(model, batch, output_dir: str,
                                      epoch: int, max_samples: int = 2,
                                      rank: int = 0):
    """Called inside train_one_epoch. Only rank 0 draws."""
    if rank != 0:
        return

    paths = batch.get("image_paths", [])
    if not paths:
        return

    B = len(paths)
    ns = min(max_samples, B)
    if ns == 0:
        return

    vis_dir = os.path.join(output_dir, VIS_DIR_NAME, f"epoch_{epoch:03d}")
    os.makedirs(vis_dir, exist_ok=True)

    for j in range(ns):
        img_path = paths[j]
        if not img_path or not os.path.exists(img_path):
            continue

        # Build single-sample batch
        single = {}
        for k, v in batch.items():
            if isinstance(v, torch.Tensor) and v.shape[0] > j:
                single[k] = v[j:j+1]
            elif isinstance(v, list) and len(v) > j:
                single[k] = [v[j]]
            elif not isinstance(v, (torch.Tensor, list)):
                single[k] = v

        with torch.no_grad():
            try:
                res = model(single, return_attention=True)
            except Exception as e:
                print(f"[Visualizer] Forward failed: {e}")
                continue

        data = prepare_visual_data(res, single, sample_idx=0)
        data["target"] = f"Epoch_{epoch:03d}_" + data.get("target", "")
        prefix = f"epoch_{epoch:03d}_sample_{j:02d}"
        generate_visualizations(data, vis_dir, prefix=prefix)


# ================================================================
#  Offline batch entry
# ================================================================
def generate_all_visualizations(model, dataloader, device: torch.device,
                                 output_dir: str, max_samples: int = 8,
                                 dataset_name: str = ""):
    """Batch visualization for eval / offline analysis."""
    model.eval()
    vis_dir = os.path.join(output_dir, VIS_DIR_NAME, dataset_name)
    os.makedirs(vis_dir, exist_ok=True)

    count = 0
    for batch in dataloader:
        if count >= max_samples:
            break

        batch_dev = {}
        for k, v in batch.items():
            batch_dev[k] = v.to(device) if isinstance(v, torch.Tensor) else v

        B_img = batch_dev.get("image", batch_dev.get("images"))
        if isinstance(B_img, torch.Tensor):
            B = B_img.shape[0]
        else:
            B = len(batch_dev.get("image_paths", batch_dev.get("img_paths", [])))

        for j in range(B):
            if count >= max_samples:
                break
            paths = batch_dev.get("image_paths", batch_dev.get("img_paths", []))
            img_path = paths[j] if j < len(paths) else ""
            if not img_path or not os.path.exists(img_path):
                count += 1
                continue

            single = {}
            for k, v in batch_dev.items():
                if isinstance(v, torch.Tensor) and v.shape[0] > j:
                    single[k] = v[j:j+1]
                elif isinstance(v, list) and len(v) > j:
                    single[k] = [v[j]]
                elif not isinstance(v, (torch.Tensor, list)):
                    single[k] = v

            with torch.no_grad():
                try:
                    res = model(single, return_attention=True)
                except Exception as e:
                    print(f"[Visualizer] Forward error: {e}")
                    count += 1
                    continue

            data = prepare_visual_data(res, single, sample_idx=0)
            generate_visualizations(data, vis_dir, prefix=f"sample_{count:03d}")
            count += 1

    print(f"[Visualizer] Generated {count} sample visualizations in {vis_dir}")


# ================================================================
#  Legacy backward-compat API (used by old scripts)
# ================================================================
def save_feature_map(feat, path, title=None, cmap=None):
    if cmap is None:
        from utils.attnviz import CMAP_FEATURE as cmap
    preset_feature_grid(path, feat, title=title or "Feature Map")


def save_prediction_with_attention(img_path, save_path, attn_map=None,
                                    target_caption="", pred_caption="", alpha=0.55):
    preset_overlay_grid(save_path, img_path,
                         [attn_map if attn_map is not None else np.zeros(49)],
                         title=f"Target: {target_caption}" + (f" | Pred: {pred_caption}" if pred_caption else ""))


def save_comprehensive_view(img_path, save_path, feature_map=None, attn_map=None,
                             target_caption="", pred_caption="", alpha=0.55):
    preset_comprehensive_grid(save_path, img_path,
                               feat_data=feature_map, attn_data=attn_map,
                               title=f"Target: {target_caption}" + (f" | Pred: {pred_caption}" if pred_caption else ""))


def save_multihead_attention(attn, img_path, save_path, token_idx=0, layer_name="", ncols=4, alpha=0.55):
    """Legacy compat — simplified. Use preset_per_query_grid for full functionality."""
    a = to_numpy(attn)
    if a.ndim == 4:
        a = a[0]
    n_heads = a.shape[0]
    cells = [a[h, token_idx, :] for h in range(n_heads)]
    labels = [f"Head {h+1}" for h in range(n_heads)]
    preset_overlay_grid(save_path, img_path, cells, row_labels=labels,
                         title=f"Multi-Head — {layer_name}" if layer_name else "Multi-Head")


def save_layerwise_attention(attn_list, img_path, save_path, layer_names=None, ncols=3, alpha=0.55):
    dec_names = layer_names or [f"Layer {i+1}" for i in range(len(attn_list))]
    preset_overlay_grid(save_path, img_path,
                         [to_numpy(t) for t in attn_list],
                         row_labels=dec_names, title="Layer-wise Attention")


def save_per_query_attention(attn_a, img_path, save_path, attn_o=None, query_labels=None, ncols=5, alpha=0.55):
    """Legacy compat — single-row version."""
    a = to_numpy(attn_a[0].mean(dim=0))
    n_a = a.shape[0]
    if attn_o is not None:
        o = to_numpy(attn_o[0].mean(dim=0))
        all_q = np.concatenate([a, o], axis=0)
        n_o = o.shape[0]
    else:
        all_q = a
        n_o = 0

    # Build labels
    labels = []
    for i in range(all_q.shape[0]):
        if i < n_a:
            labels.append(f"Attr {i+1}")
        else:
            labels.append(f"Obj {i - n_a + 1}")

    max_show = min(len(labels), 50)
    step = max(1, len(labels) // max_show)
    selected = all_q[::step][:max_show]
    sel_labels = (labels[::step][:max_show] if query_labels is None else query_labels[:max_show])

    # Wrap as list-of-lists with 1 row
    query_data = [[s] for s in selected]
    preset_per_query_grid(save_path, img_path, query_data,
                           query_labels=sel_labels, row_labels=["Attn"])


def save_text_patch_attention(attn, img_path, save_path, words, ncols=5, alpha=0.55):
    a = to_numpy(attn)
    if a.ndim == 4:
        a = a[0]
    a = a.mean(dim=0)  # average heads
    nw = min(len(words), a.shape[0])
    img = load_image(img_path)
    V = a.shape[1]
    img_toks = V - 1 if V > 1 else V

    cells = []
    for wi in range(nw):
        cells.append(a[wi, :img_toks])
    preset_overlay_grid(save_path, img_path, cells, row_labels=words[:nw],
                         title="Text-to-Image Cross-Attention")


def save_qsf_selection_attention(*args, **kwargs):
    pass  # QSF not used in current QuadDec path


def save_attention_statistics(attn_list, save_path, labels=None):
    preset_histograms(save_path, attn_list, labels=labels)


def save_channel_feature_maps(feat, save_path, num_channels=16, ncols=4, title="Channel-wise"):
    f = to_numpy(feat)
    if f.ndim == 4:
        f = f[0]
    C = f.shape[0]
    step = max(1, C // num_channels)
    sel = f[::step][:num_channels]
    labels = [f"Ch {i*step+1}" for i in range(len(sel))]
    preset_feature_grid(save_path, [sel[i] for i in range(len(sel))],
                         col_labels=labels, title=title)


def plot_loss_history(history, output_dir, is_eval=False):
    """Plot loss curves (unchanged, kept for compatibility)."""
    import json
    json_path = os.path.join(output_dir, "loss_history.json")
    with open(json_path, "w") as f:
        json.dump(history, f, indent=4)

    prefix = "val_" if is_eval else ""
    import matplotlib.pyplot as plt

    key_total = "val_total_loss" if is_eval else "total_loss"
    if key_total in history:
        plt.figure(figsize=(10, 6))
        plt.plot(history[key_total], label="Total Loss", color="#d62728", linewidth=2)
        plt.title("Total Loss", fontsize=12)
        plt.xlabel("Epoch", fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"{prefix}loss_curve_total.pdf"))
        plt.savefig(os.path.join(output_dir, f"{prefix}loss_curve_total.png"))
        plt.close()

    plt.figure(figsize=(12, 8))
    for key, values in history.items():
        if "loss" not in key.lower():
            continue
        if is_eval and "val" not in key:
            continue
        if not is_eval and "val" in key:
            continue
        plt.plot(values, label=key, linewidth=1.5)
    plt.title("Component Losses", fontsize=12)
    plt.xlabel("Epoch", fontsize=10)
    plt.yscale("log")
    plt.grid(True, which="both", ls="-", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{prefix}loss_curve_component.pdf"))
    plt.savefig(os.path.join(output_dir, f"{prefix}loss_curve_component.png"))
    plt.close()


# ================================================================
#  Internal helpers
# ================================================================
def _vit_names(layer_indices: list) -> list:
    """Convert ViT layer indices to display names."""
    names = []
    for idx in layer_indices:
        actual = idx if idx >= 0 else 12 + idx
        names.append(f"ViT L{actual + 1}")
    return names


# Legacy aliases
prepare_visual_data_from_model = prepare_visual_data
generate_paper_visualizations = generate_visualizations