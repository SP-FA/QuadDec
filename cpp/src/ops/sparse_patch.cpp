// =============================================================================
//  Patch 选择模块实现
// =============================================================================
#include "quaddec/ops/sparse_patch.h"

#include <cmath>

namespace quaddec {

ThresholdMaskResult last_layer_threshold_mask(
    const torch::Tensor& scores,
    int64_t n_per_layer,
    double threshold,
    int64_t k_min,
    double k_max_ratio,
    double degenerate_eps) {
  const int64_t B = scores.size(0);
  const int64_t total = scores.size(1);
  const int64_t n = n_per_layer;
  const int64_t n_layers = total / n;
  auto last = scores.narrow(1, total - n, n);  // [B, n]

  auto s_min = std::get<0>(last.min(-1));
  auto s_max = std::get<0>(last.max(-1));
  auto rng = s_max - s_min;
  auto scale = last.abs().mean(-1);
  auto degenerate = rng < (degenerate_eps * (scale + 1e-6));

  int64_t k_max = std::min<int64_t>(n, std::max<int64_t>(1, static_cast<int64_t>(std::ceil(n * k_max_ratio))));
  auto rng_clamped = rng.clamp_min(1e-9).unsqueeze(-1);
  auto s_norm = (last - s_min.unsqueeze(-1)) / rng_clamped;
  auto count = (s_norm > threshold).sum(-1);
  auto k = count.clamp(k_min, k_max);
  k = torch::where(degenerate, torch::full_like(k, k_max), k);

  // 按 logit 降序排名，前 k 选中
  auto sorted = last.sort(/*dim=*/-1, /*descending=*/true);
  auto order = std::get<1>(sorted);
  auto ranks = torch::arange(n, scores.options().dtype(torch::kLong)).view({1, n});
  auto picked = (ranks < k.unsqueeze(-1)).to(torch::kLong);  // [B, n]

  auto mask49 = torch::zeros({B, n}, scores.options().dtype(torch::kBool));
  mask49 = mask49.scatter(1, order, picked.to(torch::kBool));
  auto mask = mask49.repeat({1, n_layers});  // [B, L*n]
  return {mask, k, degenerate};
}

SparsePatchSelector::SparsePatchSelector(int64_t dim, double ratio_, double tau_)
    : ratio(ratio_), tau(tau_) {
  q_proj = register_module("q_proj", torch::nn::Linear(dim, dim));
  k_proj = register_module("k_proj", torch::nn::Linear(dim, dim));
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> SparsePatchSelector::forward(
    torch::Tensor patches, torch::Tensor state) {
  const int64_t B = patches.size(0);
  const int64_t N = patches.size(1);
  const int64_t D = patches.size(2);
  const int64_t k = std::max<int64_t>(1, std::min<int64_t>(N, static_cast<int64_t>(std::ceil(N * ratio))));

  auto Q = q_proj->forward(state);                              // [B, D]
  auto Kp = k_proj->forward(patches);                           // [B, N, D]
  auto scores = (Q.unsqueeze(1) * Kp).sum(-1) / std::sqrt(static_cast<double>(D));  // [B, N]

  if (k == N) {
    auto mask = torch::ones({B, N}, patches.options().dtype(torch::kBool));
    auto soft = torch::softmax(scores / tau, -1);
    return {patches, mask, soft};
  }

  auto topk = scores.topk(k, -1);
  auto indices = std::get<1>(topk);  // [B, k]
  auto mask = torch::zeros({B, N}, patches.options().dtype(torch::kBool));
  mask.scatter_(1, indices, true);

  // STE 前向：硬选择；反向：gumbel_softmax 的软权重
  auto idx_exp = indices.unsqueeze(-1).expand({-1, -1, D});
  auto hard_selected = torch::gather(patches, 1, idx_exp);  // [B, k, D]
  auto soft_weights = torch::nn::functional::gumbel_softmax(
      scores, torch::nn::functional::GumbelSoftmaxFuncOptions()
                  .tau(tau).hard(false).dim(-1));
  auto gathered_soft = torch::gather(soft_weights, 1, indices);  // [B, k]
  auto selected = hard_selected
      + gathered_soft.unsqueeze(-1) * hard_selected.detach()
      - gathered_soft.detach().unsqueeze(-1) * hard_selected.detach();
  return {selected, mask, soft_weights};
}

}  // namespace quaddec
