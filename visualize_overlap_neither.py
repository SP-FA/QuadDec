"""
============================================================================
overlap / neither 分布可视化脚本
============================================================================

目的：
  当前 DETRDecoderBlock 使用 k_e = int(M * eps_patch_ratio) 和
  k_d = int(M * delta_patch_ratio) 计算 topk 数值来选择 patch 子集。
  未来可能改用阈值来 filter mask（例如 overlap > τ_e 的 patch 才给 epsilon 看）。

  本脚本加载模型，跑一批数据，收集所有 decoder layer 的 overlap 和
  neither 值，画分布图（histogram, CDF, boxplot, per-layer stats），
  帮助确定合理的阈值。

用法：
  python visualize_overlap_neither.py \
      --config config/default.yaml \
      --checkpoint ./output/checkpoint/checkpoint_best_AUC.pth \
      --num_samples 200 \
      --output_dir ./output/overlap_neither_viz

依赖：
  torch, matplotlib, numpy, model.QuadDec, utils (项目自身)
============================================================================
"""
import os
import argparse
import math
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import DataLoader

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# ---- 项目 imports ----
from utils import load_yaml
from model import QuadDec
from dataset import make_dataset
from utils.vocab_clip import build_and_sync_vocab_text_embeddings


# ========================================================================
#  Config
# ========================================================================
DPI = 200
FMT = "png"
plt.rcParams.update({
    "font.size": 11,
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.dpi": DPI,
    "savefig.dpi": DPI,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
    "savefig.format": FMT,
})


# ========================================================================
#  数据收集
# ========================================================================
@torch.no_grad()
def collect_overlap_neither(model, dataloader, device, num_samples: int = 200):
    """
    遍历 dataloader，前向传播并用 return_attention=True 获取每层 decoder
    的 overlap / neither 张量。

    Returns:
        layers_data: list[dict], 每个 decoder layer 一个 dict:
            {
                "overlap":  np.ndarray [total_M,],  所有样本拼接
                "neither":  np.ndarray [total_M,],
            }
        M: int, 每个样本的 patch 数
    """
    model.eval()
    decoder = model.image.decoder
    num_layers = decoder.num_layers

    # 每个 layer 一个 list，先攒着再 concat
    accum = [{"overlap": [], "neither": []} for _ in range(num_layers)]
    M = None
    collected = 0

    for batch in dataloader:
        if collected >= num_samples:
            break

        # 移到 device
        batch_dev = {}
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                batch_dev[k] = v.to(device)
            else:
                batch_dev[k] = v

        B = batch_dev["image"].shape[0]

        for j in range(B):
            if collected >= num_samples:
                break

            # 构建单样本 batch
            single = {}
            for k, v in batch_dev.items():
                if isinstance(v, torch.Tensor) and v.shape[0] > j:
                    single[k] = v[j:j+1]
                elif isinstance(v, list) and len(v) > j:
                    single[k] = [v[j]]
                elif not isinstance(v, (torch.Tensor, list)):
                    single[k] = v

            try:
                res = model(single, return_attention=True)
            except Exception as e:
                print(f"  [WARN] forward failed for sample {collected}: {e}")
                continue

            attn_list = res.get("attention", [])
            if len(attn_list) != num_layers:
                print(f"  [WARN] got {len(attn_list)} attn layers, expected {num_layers}")
                continue

            for li, layer_dict in enumerate(attn_list):
                ov = layer_dict.get("overlap")      # [1, M]
                ne = layer_dict.get("neither")      # [1, M]
                if ov is None or ne is None:
                    print(f"  [WARN] layer {li} missing overlap/neither")
                    continue
                if M is None:
                    M = ov.shape[1]
                accum[li]["overlap"].append(ov.cpu().float().view(-1))
                accum[li]["neither"].append(ne.cpu().float().view(-1))

            collected += 1
            if collected % 20 == 0:
                print(f"  collected {collected}/{num_samples} samples...")

    # concat
    layers_data = []
    for li in range(num_layers):
        d = {}
        for key in ("overlap", "neither"):
            lst = accum[li][key]
            d[key] = torch.cat(lst).numpy() if lst else np.array([])
        layers_data.append(d)

    print(f"  Done. Total samples: {collected}, M={M}")
    return layers_data, M


# ========================================================================
#  绘图函数
# ========================================================================
def plot_histogram(ax, values, label, color, bins=100, xlim=None):
    """在给定 ax 上画 histogram。values 可能很长，用 log 密度。"""
    if len(values) == 0:
        ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
        return
    # 去掉极端 outlier：clip 到 99.9% 分位
    clip_max = np.percentile(values, 99.9)
    values_clipped = np.clip(values, 0, clip_max)
    ax.hist(values_clipped, bins=bins, density=True, alpha=0.6,
            color=color, edgecolor="white", linewidth=0.3, label=label)
    ax.set_ylabel("Density")
    if xlim:
        ax.set_xlim(xlim)


def plot_cdf(ax, values, label, color, xlim=None):
    """在给定 ax 上画 CDF (经验累积分布函数)。"""
    if len(values) == 0:
        ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
        return
    sorted_vals = np.sort(values)
    cdf = np.arange(1, len(sorted_vals) + 1) / len(sorted_vals)
    ax.plot(sorted_vals, cdf, color=color, linewidth=1.5, label=label)
    ax.set_ylabel("Cumulative Probability")
    ax.set_ylim(0, 1.02)
    if xlim:
        ax.set_xlim(xlim)


def plot_percentile_lines(ax, values, color, percentiles=[50, 75, 90, 95, 99],
                          ymax=1.0, linestyle="--"):
    """在 CDF 图上画百分位竖线并标注数值。"""
    for p in percentiles:
        val = np.percentile(values, p)
        ax.axvline(x=val, color=color, linestyle=linestyle, alpha=0.4, linewidth=0.8)
        ax.text(val, ymax * (p / 100 - 0.02), f"P{p}={val:.4f}",
                color=color, fontsize=7, rotation=90, va="bottom")


# ========================================================================
#  主可视化
# ========================================================================
def generate_all_plots(layers_data, M, eps_patch_ratio, delta_patch_ratio,
                       output_dir: str):
    """
    生成全套分布图：

    1. 全局 histogram（所有 layer 拼一起）
    2. Per-layer histogram 矩阵
    3. Per-layer CDF 矩阵
    4. Per-layer boxplot
    5. Per-layer summary statistics (txt + plot)
    6. 阈值建议图（在当前 top-k 阈值处标线）
    """
    os.makedirs(output_dir, exist_ok=True)
    num_layers = len(layers_data)

    k_e = max(1, int(M * eps_patch_ratio))
    k_d = max(1, int(M * delta_patch_ratio))

    # ---- 全局 concat ----
    all_overlap = np.concatenate([d["overlap"] for d in layers_data if len(d["overlap"]) > 0])
    all_neither = np.concatenate([d["neither"] for d in layers_data if len(d["neither"]) > 0])

    # ---- 1. 全局 histogram (linear + log) ----
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    plot_histogram(axes[0, 0], all_overlap, "Overlap (all layers)", "#d62728")
    axes[0, 0].set_title("Overlap — Histogram (linear density)")
    plot_histogram(axes[0, 1], all_neither, "Neither (all layers)", "#1f77b4")
    axes[0, 1].set_title("Neither — Histogram (linear density)")

    # log density
    ax_ol = axes[1, 0]
    if len(all_overlap) > 0:
        clip_max = np.percentile(all_overlap, 99.9)
        vals = np.clip(all_overlap, 0, clip_max)
        ax_ol.hist(vals, bins=100, density=True, alpha=0.6, color="#d62728",
                   edgecolor="white", linewidth=0.3, log=True)
    ax_ol.set_title("Overlap — Histogram (log density)")
    ax_ol.set_ylabel("log Density")

    ax_ne = axes[1, 1]
    if len(all_neither) > 0:
        clip_max = np.percentile(all_neither, 99.9)
        vals = np.clip(all_neither, 0, clip_max)
        ax_ne.hist(vals, bins=100, density=True, alpha=0.6, color="#1f77b4",
                   edgecolor="white", linewidth=0.3, log=True)
    ax_ne.set_title("Neither — Histogram (log density)")
    ax_ne.set_ylabel("log Density")

    fig.suptitle(f"Global Distribution (M={M}, k_e={k_e}, k_d={k_d})", fontsize=14, y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "global_histogram.png"))
    plt.close(fig)
    print(f"  saved global_histogram.png")

    # ---- 1b. 全局 CDF ----
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    xlim_ol = (np.percentile(all_overlap, 0.1), np.percentile(all_overlap, 99.9)) if len(all_overlap) else None
    xlim_ne = (np.percentile(all_neither, 0.1), np.percentile(all_neither, 99.9)) if len(all_neither) else None
    plot_cdf(axes[0], all_overlap, "Overlap", "#d62728", xlim=xlim_ol)
    plot_percentile_lines(axes[0], all_overlap, "#d62728")
    axes[0].set_title("Overlap — CDF (all layers)")
    plot_cdf(axes[1], all_neither, "Neither", "#1f77b4", xlim=xlim_ne)
    plot_percentile_lines(axes[1], all_neither, "#1f77b4")
    axes[1].set_title("Neither — CDF (all layers)")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "global_cdf.png"))
    plt.close(fig)
    print(f"  saved global_cdf.png")

    # ---- 2. Per-layer histogram 矩阵 ----
    if num_layers > 0:
        ncols = min(4, num_layers)
        nrows_ol = math.ceil(num_layers / ncols)
        fig, axes = plt.subplots(nrows_ol, ncols, figsize=(4 * ncols, 3 * nrows_ol),
                                 squeeze=False)
        for li in range(num_layers):
            r, c = divmod(li, ncols)
            ax = axes[r][c]
            ov = layers_data[li]["overlap"]
            ne = layers_data[li]["neither"]
            plot_histogram(ax, ov, f"Overlap L{li+1}", "#d62728", bins=60)
            plot_histogram(ax, ne, f"Neither L{li+1}", "#1f77b4", bins=60)
            ax.set_title(f"Layer {li+1}")
            ax.legend(fontsize=7)
        # hide empty subplots
        for idx in range(num_layers, nrows_ol * ncols):
            r, c = divmod(idx, ncols)
            axes[r][c].set_visible(False)
        fig.suptitle("Per-Layer Histogram", fontsize=14, y=1.02)
        fig.tight_layout()
        fig.savefig(os.path.join(output_dir, "per_layer_histogram.png"))
        plt.close(fig)
        print(f"  saved per_layer_histogram.png")

    # ---- 3. Per-layer CDF 矩阵（overlap 和 neither 分开） ----
    for key, color, name in [("overlap", "#d62728", "Overlap"),
                              ("neither", "#1f77b4", "Neither")]:
        fig, axes = plt.subplots(nrows_ol, ncols, figsize=(4 * ncols, 3 * nrows_ol),
                                 squeeze=False)
        for li in range(num_layers):
            r, c = divmod(li, ncols)
            ax = axes[r][c]
            vals = layers_data[li][key]
            xl = (np.percentile(vals, 0.1), np.percentile(vals, 99.9)) if len(vals) > 0 else None
            plot_cdf(ax, vals, f"{name} L{li+1}", color, xlim=xl)
            if len(vals) > 0:
                plot_percentile_lines(ax, vals, color, ymax=1.0)
            ax.set_title(f"Layer {li+1}")
            ax.legend(fontsize=7)
        for idx in range(num_layers, nrows_ol * ncols):
            r, c = divmod(idx, ncols)
            axes[r][c].set_visible(False)
        fig.suptitle(f"Per-Layer CDF — {name}", fontsize=14, y=1.02)
        fig.tight_layout()
        fig.savefig(os.path.join(output_dir, f"per_layer_cdf_{key}.png"))
        plt.close(fig)
        print(f"  saved per_layer_cdf_{key}.png")

    # ---- 4. Per-layer boxplot ----
    fig, axes = plt.subplots(1, 2, figsize=(max(8, num_layers * 0.8), 5))
    positions = list(range(1, num_layers + 1))

    ol_data = [layers_data[li]["overlap"] for li in range(num_layers)]
    ne_data = [layers_data[li]["neither"] for li in range(num_layers)]

    bp1 = axes[0].boxplot(ol_data, positions=positions, widths=0.5,
                          patch_artist=True, showfliers=True,
                          flierprops=dict(marker=".", markersize=2, alpha=0.3))
    for patch in bp1["boxes"]:
        patch.set_facecolor("#d62728")
        patch.set_alpha(0.5)
    axes[0].set_title("Overlap Distribution per Layer")
    axes[0].set_xlabel("Layer")
    axes[0].set_ylabel("Value")
    axes[0].set_xticks(positions)

    bp2 = axes[1].boxplot(ne_data, positions=positions, widths=0.5,
                          patch_artist=True, showfliers=True,
                          flierprops=dict(marker=".", markersize=2, alpha=0.3))
    for patch in bp2["boxes"]:
        patch.set_facecolor("#1f77b4")
        patch.set_alpha(0.5)
    axes[1].set_title("Neither Distribution per Layer")
    axes[1].set_xlabel("Layer")
    axes[1].set_ylabel("Value")
    axes[1].set_xticks(positions)

    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "per_layer_boxplot.png"))
    plt.close(fig)
    print(f"  saved per_layer_boxplot.png")

    # ---- 5. 统计摘要 ----
    stats_path = os.path.join(output_dir, "distribution_stats.txt")
    with open(stats_path, "w") as f:
        f.write(f"Distribution Statistics\n")
        f.write(f"{'='*60}\n")
        f.write(f"M (patches per sample): {M}\n")
        f.write(f"eps_patch_ratio: {eps_patch_ratio}  →  k_e = {k_e}  ({k_e/M*100:.1f}%)\n")
        f.write(f"delta_patch_ratio: {delta_patch_ratio}  →  k_d = {k_d}  ({k_d/M*100:.1f}%)\n")
        f.write(f"num_layers: {num_layers}\n\n")

        # 全局 stats
        for key, name in [("overlap", "Overlap"), ("neither", "Neither")]:
            all_vals = np.concatenate([layers_data[li][key] for li in range(num_layers)
                                       if len(layers_data[li][key]) > 0])
            if len(all_vals) == 0:
                continue
            f.write(f"--- Global {name} (all layers) ---\n")
            for p in [1, 5, 10, 25, 50, 75, 90, 95, 99]:
                f.write(f"  P{p:2d}: {np.percentile(all_vals, p):.6f}\n")
            f.write(f"  mean: {np.mean(all_vals):.6f}\n")
            f.write(f"  std:  {np.std(all_vals):.6f}\n")
            f.write(f"  min:  {np.min(all_vals):.6f}\n")
            f.write(f"  max:  {np.max(all_vals):.6f}\n\n")

        # per-layer stats
        for li in range(num_layers):
            f.write(f"--- Layer {li+1} ---\n")
            for key, name in [("overlap", "Overlap"), ("neither", "Neither")]:
                vals = layers_data[li][key]
                if len(vals) == 0:
                    f.write(f"  {name}: no data\n")
                    continue
                f.write(f"  {name}:\n")
                for p in [1, 5, 10, 25, 50, 75, 90, 95, 99]:
                    f.write(f"    P{p:2d}: {np.percentile(vals, p):.6f}\n")
                f.write(f"    mean: {np.mean(vals):.6f}  std: {np.std(vals):.6f}\n")
                f.write(f"    min:  {np.min(vals):.6f}  max:  {np.max(vals):.6f}\n")
            f.write("\n")

        # 阈值建议：当前 top-k 对应的实际 overlap / neither 值
        f.write(f"{'='*60}\n")
        f.write(f"Threshold Reference (current top-k effective thresholds)\n")
        f.write(f"{'='*60}\n")
        for li in range(num_layers):
            ov = layers_data[li]["overlap"]
            ne = layers_data[li]["neither"]
            if len(ov) == 0 or len(ne) == 0:
                continue
            # 排序后取第 (M - k_e) 大的作为 overlap threshold
            if k_e < M:
                ov_sorted = np.sort(ov)
                ov_thresh = ov_sorted[-k_e]  # 第 k_e 大的值 ≈ top-k 的 cutoff
            else:
                ov_thresh = np.min(ov)
            if k_d < M:
                ne_sorted = np.sort(ne)
                ne_thresh = ne_sorted[-k_d]
            else:
                ne_thresh = np.min(ne)
            f.write(f"  Layer {li+1}: overlap topk cutoff ≈ {ov_thresh:.6f}, "
                    f"neither topk cutoff ≈ {ne_thresh:.6f}\n")

    print(f"  saved distribution_stats.txt")

    # ---- 6. 阈值建议图（在 CDF 上标记当前 k_e/k_d 位置） ----
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    # overlap
    ax = axes[0]
    if len(all_overlap) > 0:
        sorted_ov = np.sort(all_overlap)
        cdf_ov = np.arange(1, len(sorted_ov) + 1) / len(sorted_ov)
        ax.plot(sorted_ov, cdf_ov, color="#d62728", linewidth=1.5, label="Overlap CDF")
        ax.set_xlim(np.percentile(all_overlap, 0.1), np.percentile(all_overlap, 99.9))
        # 标记 top-k 截断点
        if k_e < M:
            ov_thresh = sorted_ov[-k_e * len(layers_data)]  # approx: top k_e across all samples
            # 更精确：对每个样本找第 k_e 大的值，再取平均
            # 简化：全局排序后取对应分位
            pct_k_e = 100 * (1 - k_e / M)
            val_at_k = np.percentile(all_overlap, pct_k_e)
            ax.axvline(x=val_at_k, color="black", linestyle="--", linewidth=1.5,
                       label=f"Top-k_e cutoff (P{pct_k_e:.1f})={val_at_k:.4f}")
        ax.set_title(f"Overlap CDF with current k_e={k_e} threshold")
        ax.legend(fontsize=8)
        ax.set_ylabel("Cumulative Probability")

    # neither
    ax = axes[1]
    if len(all_neither) > 0:
        sorted_ne = np.sort(all_neither)
        cdf_ne = np.arange(1, len(sorted_ne) + 1) / len(sorted_ne)
        ax.plot(sorted_ne, cdf_ne, color="#1f77b4", linewidth=1.5, label="Neither CDF")
        ax.set_xlim(np.percentile(all_neither, 0.1), np.percentile(all_neither, 99.9))
        if k_d < M:
            pct_k_d = 100 * (1 - k_d / M)
            val_at_k = np.percentile(all_neither, pct_k_d)
            ax.axvline(x=val_at_k, color="black", linestyle="--", linewidth=1.5,
                       label=f"Top-k_d cutoff (P{pct_k_d:.1f})={val_at_k:.4f}")
        ax.set_title(f"Neither CDF with current k_d={k_d} threshold")
        ax.legend(fontsize=8)
        ax.set_ylabel("Cumulative Probability")

    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "threshold_reference.png"))
    plt.close(fig)
    print(f"  saved threshold_reference.png")


# ========================================================================
#  Main
# ========================================================================
def main():
    parser = argparse.ArgumentParser(description="Visualize overlap/neither distributions")
    parser.add_argument("--config", type=str, default="./config/default.yaml",
                        help="Path to config YAML")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to model checkpoint (.pth). If not given, uses cfg.checkpoint or skips loading.")
    parser.add_argument("--num_samples", type=int, default=200,
                        help="Number of samples to collect (default 200)")
    parser.add_argument("--output_dir", type=str, default="./output/overlap_neither_viz",
                        help="Output directory for plots")
    parser.add_argument("--device", type=str, default="cuda:0",
                        help="Device to run on")
    args = parser.parse_args()

    cfg = load_yaml(args.config)

    # device
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # dataset (只需要 eval 做可视化)
    print("Loading dataset...")
    train_dataset, eval_dataset = make_dataset(
        "C_GQA", cfg.dataset, cfg.train_split, cfg.eval_split, cfg.ow
    )
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=cfg.B // 2,  # 小一点，单卡
        shuffle=True,
        num_workers=min(4, cfg.num_workers // 2),
        collate_fn=eval_dataset.collate_fn,
        drop_last=False,
    )
    print(f"  Eval dataset size: {len(eval_dataset)}, batches: {len(eval_loader)}")

    # model
    print("Building model...")
    model = QuadDec(cfg).to(device)

    # vocab embeddings
    print("Building vocab embeddings...")
    t_a, t_o, t_c = build_and_sync_vocab_text_embeddings(
        model.image.backbone, eval_dataset, cfg.dim, rank=0, world_size=1
    )
    model.set_vocab_embeddings((t_a, t_o, t_c))

    # load checkpoint
    ckpt_path = args.checkpoint or cfg.get("checkpoint", None)
    if ckpt_path and os.path.exists(ckpt_path):
        print(f"Loading checkpoint: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"], strict=False)
        print(f"  Loaded (epoch {ckpt.get('epoch', '?')})")
    else:
        print(f"  [WARN] No checkpoint loaded (path={ckpt_path}). Using random weights!")

    # 实际 eps/delta ratio
    eps_patch_ratio = cfg.get("eps_patch_ratio", 0.2)
    delta_patch_ratio = cfg.get("delta_patch_ratio", 0.4)

    # collect
    print(f"Collecting overlap/neither from {args.num_samples} samples...")
    layers_data, M = collect_overlap_neither(model, eval_loader, device,
                                             num_samples=args.num_samples)

    # plot
    print(f"Generating plots to {args.output_dir}...")
    generate_all_plots(layers_data, M, eps_patch_ratio, delta_patch_ratio,
                       args.output_dir)

    print(f"\nDone! All outputs saved to {args.output_dir}")
    print(f"  - global_histogram.png")
    print(f"  - global_cdf.png")
    print(f"  - per_layer_histogram.png")
    print(f"  - per_layer_cdf_overlap.png / per_layer_cdf_neither.png")
    print(f"  - per_layer_boxplot.png")
    print(f"  - threshold_reference.png")
    print(f"  - distribution_stats.txt")


if __name__ == "__main__":
    main()