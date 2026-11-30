#!/usr/bin/env python3
"""Parse ablation summary log and produce a ranked comparison table."""
import re
import sys
from pathlib import Path
from collections import defaultdict

SUMMARY_LOG = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
    "/home/spfa/repo/QuadDec/log/CORE/ablation/ablation_20261127_130533.log"
)

# Baseline from CORE branch default run (runner.log on 2026-11-27)
BASELINE = {
    "AUC": 0.1037, "HM": 0.2651, "Seen": 0.3892, "Unseen": 0.3216,
    "Attr Acc": 0.4078, "Obj Acc": 0.5151, "Attr Head Acc": 0.4027,
    "Obj Head Acc": 0.5147, "Comp Head Acc": 0.2435, "CLS Head Acc": 0.0238,
}
METRIC_KEYS = list(BASELINE.keys())

# Parse summary log
text = SUMMARY_LOG.read_text()
# Split into per-experiment blocks
blocks = re.split(r"={5,}\n训练总结", text)

results = {}
for block in blocks[1:]:  # skip header
    label_m = re.search(r"标签:\s+config:\s+(\S+)", block)
    if not label_m:
        continue
    name = label_m.group(1)
    metrics = {}
    for key in METRIC_KEYS:
        m = re.search(rf"{key}\s+:\s+([0-9.]+)\s+@", block)
        if m:
            metrics[key] = float(m.group(1))
    if metrics:
        results[name] = metrics

# ── Per-experiment table ─────────────────────────────────────────────
HEADER = f"{'Experiment':<30}" + "".join(f"{k:>14}" for k in METRIC_KEYS)
SEP = "-" * len(HEADER)

print("=" * len(HEADER))
print("  ABLATION RESULTS vs BASELINE (Δ = experiment − baseline)")
print("=" * len(HEADER))
print()
print(HEADER)
print(SEP)

# Default baseline row
print(f"{'BASELINE (default config)':<30}", end="")
for k in METRIC_KEYS:
    print(f"{BASELINE[k]:>14.4f}", end="")
print()
print(SEP)

for name in sorted(results.keys()):
    m = results[name]
    short = name.replace(".yaml", "")
    print(f"{short:<30}", end="")
    for k in METRIC_KEYS:
        val = m.get(k, float("nan"))
        delta = val - BASELINE[k]
        sign = "+" if delta > 0 else ""
        indicator = "*" if abs(delta) >= 0.005 else " "
        print(f"{val:>7.4f} {indicator}{sign}{delta:+.4f}", end="")
    print()

print(SEP)
print()

# ── Top/Bottom 3 by AUC ──────────────────────────────────────────────
print("=" * 80)
print("  RANKED BY AUC")
print("=" * 80)
ranked = sorted(results.items(), key=lambda x: x[1].get("AUC", 0), reverse=True)
for i, (name, m) in enumerate(ranked):
    auc = m.get("AUC", 0)
    delta = auc - BASELINE["AUC"]
    sign = "+" if delta > 0 else ""
    bar = "█" * max(0, int(auc * 1000))
    print(f"  {i+1:>2}. {name:<35} AUC={auc:.4f}  ({sign}{delta:+.4f})  {bar}")
print()

# ── Top/Bottom 3 by HM ───────────────────────────────────────────────
print("=" * 80)
print("  RANKED BY HM")
print("=" * 80)
ranked_hm = sorted(results.items(), key=lambda x: x[1].get("HM", 0), reverse=True)
for i, (name, m) in enumerate(ranked_hm):
    hm = m.get("HM", 0)
    delta = hm - BASELINE["HM"]
    sign = "+" if delta > 0 else ""
    bar = "█" * int(hm * 1000)
    print(f"  {i+1:>2}. {name:<35} HM={hm:.4f}   ({sign}{delta:+.4f})  {bar}")
print()

# ── Delta matrix for primary metrics ──────────────────────────────────
PRIMARY = ["AUC", "HM", "Unseen", "Seen"]
print("=" * 80)
print("  DELTA FROM BASELINE (AUC / HM / Unseen / Seen)")
print("=" * 80)
deltas = []
for name, m in results.items():
    d_auc = m.get("AUC", 0) - BASELINE["AUC"]
    d_hm = m.get("HM", 0) - BASELINE["HM"]
    d_unseen = m.get("Unseen", 0) - BASELINE["Unseen"]
    d_seen = m.get("Seen", 0) - BASELINE["Seen"]
    score = d_auc + d_hm  # composite for sorting
    deltas.append((score, name, d_auc, d_hm, d_unseen, d_seen))

deltas.sort(reverse=True)
print(f"  {'Experiment':<30} {'AUC':>8} {'HM':>8} {'Unseen':>8} {'Seen':>8}  {'Composite':>10}")
print(f"  {'-'*30} {'-'*8} {'-'*8} {'-'*8} {'-'*8}  {'-'*10}")
for score, name, da, dh, du, ds in deltas:
    sign_a = "+" if da > 0 else ""
    sign_h = "+" if dh > 0 else ""
    sign_u = "+" if du > 0 else ""
    sign_s = "+" if ds > 0 else ""
    star = " ★" if score > 0 else ""
    print(f"  {name.replace('.yaml',''):<30} {sign_a}{da:+.4f} {sign_h}{dh:+.4f} {sign_u}{du:+.4f} {sign_s}{ds:+.4f}  {score:+.4f}{star}")
print()

# ── Group summaries ───────────────────────────────────────────────────
print("=" * 80)
print("  GROUP SUMMARY (best per group, ranked by AUC)")
print("=" * 80)
groups = {
    "A: Patch Threshold":  ["a1", "a2", "a3", "a4", "a5"],
    "B: Memory Bank":      ["b1", "b2", "b3", "b4"],
    "C: Stage 1":          ["c1", "c2"],
    "D: Layer Indices":    ["d1", "d2", "d3", "d4"],
    "E: LR/Temperature":   ["e1", "e2", "e3"],
    "F: Regularization":   ["f1", "f2"],
    "G: Inference Weight": ["g1", "g2"],
    "H: Visual Finetune":  ["h1", "h2"],
}
for gname, prefixes in groups.items():
    group_results = [(n, m) for n, m in results.items() for p in prefixes if n.startswith(p)]
    if not group_results:
        continue
    best = max(group_results, key=lambda x: x[1].get("AUC", 0))
    print(f"\n  {gname}:")
    for n, m in sorted(group_results, key=lambda x: x[1].get("AUC", 0), reverse=True):
        auc = m.get("AUC", 0)
        hm = m.get("HM", 0)
        da = auc - BASELINE["AUC"]
        dh = hm - BASELINE["HM"]
        marker = " ← BEST" if n == best[0] else ""
        print(f"    {n.replace('.yaml',''):<30} AUC={auc:.4f} ({da:+.4f})  HM={hm:.4f} ({dh:+.4f}){marker}")