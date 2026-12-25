// =============================================================================
//  注意力模块（对应 Python model/attention.py）
//
//  MultiHeadAttention 返回 (output, scores)，其中 scores 是 softmax 前的
//  logits [B, H, Nq, Nk]；CORE 的末层阈值 patch 选择依赖该 logits。
//  参数命名与 Python 一致：<prefix>/{Q,K,V,linear}.{weight,bias}
// =============================================================================
#pragma once

#include "quaddec/core/param_tree.h"

#include <torch/torch.h>

namespace quaddec {

class MultiHeadAttention : public ParamModule {
 public:
  MultiHeadAttention(int64_t dim, int64_t n_heads, double dropout = 0.1,
                     const std::string& prefix = "");

  /// Args:
  ///   q: [B, Nq, C], k: [B, Nk, C], v: [B, Nk, C]
  ///   mask: 可选 bool [B, Nk] 或 [B, Nq, Nk]，0 位置在 softmax 前置为下界
  ///   normalized: true 时不除以 sqrt(d_heads)
  ///   bias: 可选，加到 scores 上
  /// Returns: (output [B, Nq, C], scores [B, H, Nq, Nk])
  std::pair<torch::Tensor, torch::Tensor> forward(
      torch::Tensor q, torch::Tensor k, torch::Tensor v,
      const c10::optional<torch::Tensor>& mask = c10::nullopt,
      bool normalized = false,
      const c10::optional<torch::Tensor>& bias = c10::nullopt);

  torch::Tensor Q_w, Q_b, K_w, K_b, V_w, V_b, lin_w, lin_b;
  int64_t dim = 0;
  int64_t n_heads = 0;
  int64_t d_heads = 0;
  double dropout_p = 0.1;
};

}  // namespace quaddec
