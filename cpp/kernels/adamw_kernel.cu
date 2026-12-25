// =============================================================================
//  融合 AdamW 更新 kernel（单次 launch 更新整个参数张量）
//
//  数学与 torch.optim.AdamW 完全一致（decoupled weight decay）：
//    step += 1
//    bc1 = 1 - beta1^step, bc2 = 1 - beta2^step
//    m = beta1*m + (1-beta1)*g
//    v = beta2*v + (1-beta2)*g^2
//    p = p - lr * (m/bc1) / (sqrt(v/bc2) + eps) - lr * wd * p
// =============================================================================
#include <cuda_runtime.h>
#include <torch/torch.h>
#include <ATen/cuda/CUDAContext.h>
#include <cmath>

namespace quaddec {
namespace cuda_ops {

namespace {

__global__ void adamw_update_kernel(
    float* __restrict__ p, const float* __restrict__ g,
    float* __restrict__ m, float* __restrict__ v,
    int64_t n, float lr, float beta1, float beta2,
    float one_minus_beta1, float one_minus_beta2,
    float bias_correction1_inv, float bias_correction2_inv,
    float eps, float weight_decay) {
  int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  if (i >= n) return;
  float grad = g[i];
  float m_new = beta1 * m[i] + one_minus_beta1 * grad;
  float v_new = beta2 * v[i] + one_minus_beta2 * grad * grad;
  m[i] = m_new;
  v[i] = v_new;
  float m_hat = m_new * bias_correction1_inv;
  float v_hat = v_new * bias_correction2_inv;
  float denom = sqrtf(v_hat) + eps;
  float p_new = p[i] * (1.0f - lr * weight_decay) - lr * m_hat / denom;
  p[i] = p_new;
}

/// 在给定流上对连续 float32 张量执行 AdamW 更新。
void fused_adamw_step_cuda(
    torch::Tensor& param, const torch::Tensor& grad,
    torch::Tensor& exp_avg, torch::Tensor& exp_avg_sq,
    int64_t step, double lr, double beta1, double beta2, double eps,
    double weight_decay) {
  const int64_t n = param.numel();
  if (n == 0) return;
  const float bc1 = 1.0f - std::pow(static_cast<float>(beta1), static_cast<float>(step));
  const float bc2 = 1.0f - std::pow(static_cast<float>(beta2), static_cast<float>(step));
  int block = 256;
  int grid = static_cast<int>((n + block - 1) / block);
  auto stream = at::cuda::getCurrentCUDAStream();
  adamw_update_kernel<<<grid, block, 0, stream>>>(
      param.data_ptr<float>(), grad.data_ptr<float>(),
      exp_avg.data_ptr<float>(), exp_avg_sq.data_ptr<float>(),
      n, static_cast<float>(lr), static_cast<float>(beta1),
      static_cast<float>(beta2), static_cast<float>(1.0 - beta1),
      static_cast<float>(1.0 - beta2), 1.0f / bc1, 1.0f / bc2,
      static_cast<float>(eps), static_cast<float>(weight_decay));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

void fused_adamw_step_tensor(
    torch::Tensor& param, const torch::Tensor& grad,
    torch::Tensor& exp_avg, torch::Tensor& exp_avg_sq,
    int64_t step, double lr, double beta1, double beta2, double eps,
    double weight_decay) {
  if (param.is_cuda() && param.scalar_type() == torch::kFloat32 &&
      param.is_contiguous() && grad.is_contiguous()) {
    fused_adamw_step_cuda(param, grad, exp_avg, exp_avg_sq, step, lr,
                          beta1, beta2, eps, weight_decay);
    return;
  }
  // CPU / 非 fp32 回退
  torch::NoGradGuard ng;
  auto g = grad.to(param.scalar_type());
  auto m_new = beta1 * exp_avg + (1.0 - beta1) * g;
  auto v_new = beta2 * exp_avg_sq + (1.0 - beta2) * g * g;
  exp_avg.copy_(m_new);
  exp_avg_sq.copy_(v_new);
  double bc1 = 1.0 - std::pow(beta1, static_cast<double>(step));
  double bc2 = 1.0 - std::pow(beta2, static_cast<double>(step));
  auto denom = (v_new / bc2).sqrt() + eps;
  param.mul_(1.0 - lr * weight_decay);
  param.addcdiv_(m_new / bc1, denom, -lr);
}

}  // namespace cuda_ops
}  // namespace quaddec
