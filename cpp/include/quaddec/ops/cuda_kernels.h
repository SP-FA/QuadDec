// =============================================================================
//  自定义 CUDA kernels 接口（实现位于 cpp/kernels/*.cu）
//
//  所有 kernel 均提供纯 C++ 声明，供上层算子调用，并对 CPU 输入提供回退
//  （保证单元测试在无 GPU 环境下也可运行）。
// =============================================================================
#pragma once

#include <torch/torch.h>

namespace quaddec {
namespace cuda_ops {

/// CORE 末层阈值 patch 选择（融合 kernel）。
///   scores: [B, total] float; n_per_layer: 每层 patch 数
/// 输出：
///   mask:       [B, total] bool（top-k 位置在每层平铺）
///   k:          [B] int64
///   degenerate: [B] bool
void last_layer_threshold_mask(
    torch::Tensor& mask, torch::Tensor& k, torch::Tensor& degenerate,
    const torch::Tensor& scores, int64_t n_per_layer,
    double threshold, int64_t k_min, double k_max_ratio, double eps);

/// 沿最后一维 L2 归一化的融合前向/反向（自定义 autograd Function）。
torch::Tensor l2_normalize_lastdim(const torch::Tensor& x, double eps = 1e-8);

/// QuickGELU 激活（自定义 autograd Function，融合前后向 kernel）。
torch::Tensor quick_gelu(const torch::Tensor& x);

/// 记忆库单层加权聚合：对 s [B,K,C] 按 patch 权重 pw [B,K] 平均，
/// 再按层权重 lw [B] 累加到 acc [B,C]，同时累加 w_sum [B]。
void bank_layer_accum(
    torch::Tensor& acc, torch::Tensor& w_sum,
    const torch::Tensor& s, const torch::Tensor& pw,
    const torch::Tensor& lw);

/// 记忆库逐行 z-score（仅在 valid 类别上统计）：x [B,C] float, valid [C] bool。
torch::Tensor bank_row_zscore(const torch::Tensor& x, const torch::Tensor& valid);

/// 融合 AdamW 单张量更新（CUDA 走自定义 kernel；其它设备回退到 torch 实现）。
/// 数学与 torch.optim.AdamW 一致（decoupled weight decay）。
void fused_adamw_step_tensor(
    torch::Tensor& param, const torch::Tensor& grad,
    torch::Tensor& exp_avg, torch::Tensor& exp_avg_sq,
    int64_t step, double lr, double beta1, double beta2, double eps,
    double weight_decay);

}  // namespace cuda_ops
}  // namespace quaddec
