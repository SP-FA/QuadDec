// =============================================================================
//  通用神经网络模块实现
// =============================================================================
#include "quaddec/ops/modules.h"

#include <cmath>

namespace quaddec {

torch::Tensor safe_batch_norm_1d(torch::Tensor x, const torch::Tensor& running_mean,
                                 const torch::Tensor& running_var,
                                 const torch::Tensor& weight,
                                 const torch::Tensor& bias, bool training,
                                 double momentum, double eps) {
  if (training && x.dim() >= 2 && x.size(0) == 1) {
    return torch::batch_norm(x, weight, bias, running_mean, running_var,
                             /*training=*/false, momentum, eps, true);
  }
  return torch::batch_norm(x, weight, bias, running_mean, running_var, training,
                           momentum, eps, true);
}

PredictHead::PredictHead(int64_t dim, int64_t hidden_mult, double dropout_,
                         const std::string& prefix)
    : dropout_p(dropout_) {
  int64_t hidden = dim * hidden_mult;
  auto opts = torch::TensorOptions().dtype(torch::kFloat32);
  auto init_w = [&](int64_t o, int64_t i) {
    auto w = torch::empty({o, i}, opts);
    torch::nn::init::kaiming_uniform_(w, std::sqrt(5.0));
    float bound = 1.0f / std::sqrt(static_cast<float>(i));
    return w.uniform_(-bound, bound);
  };
  auto init_b = [&](int64_t o) {
    float bound = 1.0f / std::sqrt(static_cast<float>(o));
    return torch::empty({o}, opts).uniform_(-bound, bound);
  };
  std::string p = prefix.empty() ? "" : (prefix + ".");
  lin1_w = register_param(p + "linear1.weight", init_w(hidden, dim));
  lin1_b = register_param(p + "linear1.bias", init_b(hidden));
  lin2_w = register_param(p + "linear2.weight", init_w(dim, hidden));
  lin2_b = register_param(p + "linear2.bias", init_b(dim));
  bn_w = register_param(p + "norm.weight", torch::ones({hidden}, opts));
  bn_b = register_param(p + "norm.bias", torch::zeros({hidden}, opts));
  bn_rm = register_buffer(p + "norm.running_mean", torch::zeros({hidden}, opts));
  bn_rv = register_buffer(p + "norm.running_var", torch::ones({hidden}, opts));
  bn_nbt = register_buffer(p + "norm.num_batches_tracked",
                           torch::zeros({}, torch::TensorOptions().dtype(torch::kLong)));
}

torch::Tensor PredictHead::forward(torch::Tensor x) {
  x = torch::nn::functional::linear(x, lin1_w, lin1_b);
  x = safe_batch_norm_1d(x, bn_rm, bn_rv, bn_w, bn_b, training_, bn_momentum, bn_eps);
  x = torch::relu(x);
  x = torch::dropout(x, dropout_p, training_);
  x = torch::nn::functional::linear(x, lin2_w, lin2_b);
  return x;
}

}  // namespace quaddec
