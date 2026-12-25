// =============================================================================
//  Patch 选择模块（对应 Python model/sparse_patch.py）
// =============================================================================
#pragma once

#include <torch/torch.h>
#include <vector>

namespace quaddec {

/// 末层 logit 阈值选择，mask 平铺到所有层。
///
/// Args:
///   scores:      [B, L*n]（末层 logit 排在最后；平铺顺序与 Python 相同）
///   n_per_layer: 每层 patch 数 n
///   threshold / k_min / k_max_ratio / degenerate_eps 同 Python
/// Returns:
///   mask:       [B, L*n] bool
///   k:          [B] int64，每样本选取数
///   degenerate: [B] bool
struct ThresholdMaskResult {
  torch::Tensor mask;
  torch::Tensor k;
  torch::Tensor degenerate;
};

ThresholdMaskResult last_layer_threshold_mask(
    const torch::Tensor& scores,
    int64_t n_per_layer,
    double threshold = 0.5,
    int64_t k_min = 5,
    double k_max_ratio = 0.5,
    double degenerate_eps = 1e-3);

/// CSPQ 的 STE top-k 稀疏 patch 选择器。
class SparsePatchSelector : public torch::nn::Module {
 public:
  SparsePatchSelector(int64_t dim, double ratio = 1.0, double tau = 1.0);

  /// Args:
  ///   patches: [B, N, D]
  ///   state:   [B, C]
  /// Returns: (selected [B, K, D], mask [B, N] bool, soft_weights [B, N])
  std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> forward(
      torch::Tensor patches, torch::Tensor state);

  torch::nn::Linear q_proj{nullptr};
  torch::nn::Linear k_proj{nullptr};
  double ratio = 1.0;
  double tau = 1.0;
};

}  // namespace quaddec
