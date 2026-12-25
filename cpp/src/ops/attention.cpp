// =============================================================================
//  注意力模块实现
// =============================================================================
#include "quaddec/ops/attention.h"

#include <cmath>
#include <limits>

namespace quaddec {

namespace {

double dtype_min(torch::ScalarType t) {
  switch (t) {
    case torch::kFloat16: return -65504.0;
    case torch::kBFloat16: return -3.3895313892515355e38;
    case torch::kFloat32: return -3.4028234663852886e38;
    case torch::kDouble: return -1.7976931348623157e308;
    default: return std::numeric_limits<double>::lowest();
  }
}

}  // namespace

MultiHeadAttention::MultiHeadAttention(int64_t dim_, int64_t n_heads_,
                                       double dropout_, const std::string& prefix)
    : dim(dim_), n_heads(n_heads_), d_heads(dim_ / n_heads_), dropout_p(dropout_) {
  TORCH_CHECK(dim_ % n_heads_ == 0,
              "dim 必须能被 n_heads 整除: dim=", dim_, " n_heads=", n_heads_);
  auto wopts = torch::TensorOptions().dtype(torch::kFloat32);
  auto init_w = [&](int64_t o, int64_t i) {
    auto w = torch::empty({o, i}, wopts);
    torch::nn::init::kaiming_uniform_(w, std::sqrt(5.0));
    float bound = 1.0f / std::sqrt(static_cast<float>(i));
    return w.uniform_(-bound, bound);
  };
  std::string p = prefix.empty() ? "" : (prefix + ".");
  Q_w = register_param(p + "Q.weight", init_w(dim_, dim_));
  Q_b = register_param(p + "Q.bias", torch::zeros({dim_}, wopts));
  K_w = register_param(p + "K.weight", init_w(dim_, dim_));
  K_b = register_param(p + "K.bias", torch::zeros({dim_}, wopts));
  V_w = register_param(p + "V.weight", init_w(dim_, dim_));
  V_b = register_param(p + "V.bias", torch::zeros({dim_}, wopts));
  lin_w = register_param(p + "linear.weight", init_w(dim_, dim_));
  lin_b = register_param(p + "linear.bias", torch::zeros({dim_}, wopts));
}

std::pair<torch::Tensor, torch::Tensor> MultiHeadAttention::forward(
    torch::Tensor q, torch::Tensor k, torch::Tensor v,
    const c10::optional<torch::Tensor>& mask, bool normalized,
    const c10::optional<torch::Tensor>& bias) {
  const int64_t B = q.size(0);
  const int64_t Nq = q.size(1);
  const int64_t Nk = k.size(1);
  // 注意：与 Python model/attention.py 保持数值一致——Python 中
  // Attention.forward 里 `_, _, C, _ = q.shape` 取的是 q 的第 3 维（查询长度
  // Nq），因此缩放为 1/sqrt(Nq)，而非 1/sqrt(d_heads)。
  const double scale = normalized ? 1.0 : (1.0 / std::sqrt(static_cast<double>(Nq)));

  auto project = [&](torch::Tensor x, const torch::Tensor& w,
                     const torch::Tensor& b, int64_t N) {
    auto y = torch::nn::functional::linear(x, w, b);  // [B, N, C]
    return y.view({B, N, n_heads, d_heads}).transpose(1, 2).contiguous();
  };
  auto qh = project(q, Q_w, Q_b, Nq);
  auto kh = project(k, K_w, K_b, Nk);
  auto vh = project(v, V_w, V_b, Nk);

  auto scores = torch::matmul(qh, kh.transpose(-2, -1));
  if (!normalized) scores = scores * scale;

  if (mask.has_value()) {
    auto m = *mask;
    if (m.dim() == 2) {
      m = m.view({B, 1, 1, Nk});
    } else if (m.dim() == 3) {
      m = m.view({B, 1, Nq, Nk});
    }
    const double neg = dtype_min(scores.scalar_type());
    scores = scores.masked_fill(m == 0, neg);
  }
  if (bias.has_value()) scores = scores + *bias;

  auto attn = torch::softmax(scores, -1);
  if (dropout_p > 0.0 && training_) attn = torch::dropout(attn, dropout_p, true);
  auto output = torch::matmul(attn, vh);
  output = output.transpose(1, 2).contiguous().view({B, Nq, dim});
  output = torch::nn::functional::linear(output, lin_w, lin_b);
  if (dropout_p > 0.0) output = torch::dropout(output, dropout_p, training_);
  return {output, scores};
}

}  // namespace quaddec
