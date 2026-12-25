// =============================================================================
//  通用神经网络模块（对应 Python model/FFN.py）
//
//  PredictHead 参数命名：<prefix>/linear1.{weight,bias}, norm.{weight,bias,
//  running_mean,running_var,num_batches_tracked}, linear2.{weight,bias}
//  SafeBatchNorm1d 语义：训练模式下 N==1 时用 running stats 前向。
// =============================================================================
#pragma once

#include "quaddec/core/param_tree.h"

#include <torch/torch.h>

namespace quaddec {

class PredictHead : public ParamModule {
 public:
  PredictHead(int64_t dim, int64_t hidden_mult = 2, double dropout = 0.2,
              const std::string& prefix = "");

  torch::Tensor forward(torch::Tensor x);

  torch::Tensor lin1_w, lin1_b, lin2_w, lin2_b;
  torch::Tensor bn_w, bn_b, bn_rm, bn_rv, bn_nbt;
  double dropout_p = 0.2;
  double bn_momentum = 0.1;
  double bn_eps = 1e-5;
};

/// Safe BatchNorm1d：训练模式 N==1 回退 running stats。
torch::Tensor safe_batch_norm_1d(
    torch::Tensor x, const torch::Tensor& running_mean,
    const torch::Tensor& running_var, const torch::Tensor& weight,
    const torch::Tensor& bias, bool training, double momentum, double eps);

}  // namespace quaddec
