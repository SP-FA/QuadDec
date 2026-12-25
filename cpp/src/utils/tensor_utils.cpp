// =============================================================================
//  张量通用工具实现
// =============================================================================
#include "quaddec/utils/tensor_utils.h"

namespace quaddec {

torch::Tensor vocab_logits(
    const torch::Tensor& z,
    const torch::Tensor& vocab_emb,
    double temperature) {
  auto zf = z.to(torch::kFloat32);
  zf = torch::nn::functional::normalize(
      zf, torch::nn::functional::NormalizeFuncOptions().dim(-1).eps(1e-8));
  auto ef = vocab_emb.to(torch::kFloat32);
  return torch::matmul(zf, ef.t()) / temperature;
}

torch::Tensor to_cpu(const torch::Tensor& t) {
  return t.detach().to(torch::Device(torch::kCPU)).clone();
}

}  // namespace quaddec
