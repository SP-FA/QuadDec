// =============================================================================
//  归一化 / 激活融合 CUDA kernels（前向 + 反向）
// =============================================================================
#include "quaddec/ops/cuda_kernels.h"

#include <ATen/cuda/CUDAContext.h>
#include <torch/csrc/autograd/custom_function.h>
#include <cuda_runtime.h>

namespace quaddec {
namespace cuda_ops {

namespace {

// ---- l2_normalize_lastdim ------------------------------------------------
__global__ void l2_norm_fwd_kernel(const float* x, float* y, float* inv,
                                   int64_t N, int64_t D, float eps) {
  int64_t row = blockIdx.x;
  if (row >= N) return;
  const float* xr = x + row * D;
  float* yr = y + row * D;
  float ss = 0.0f;
  for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
    float v = xr[d];
    ss += v * v;
  }
  // block reduce sum
  __shared__ float smem[32];
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffff, ss, off);
  if (lane == 0) smem[warp] = ss;
  __syncthreads();
  int nwarps = (blockDim.x + 31) >> 5;
  ss = (threadIdx.x < nwarps) ? smem[threadIdx.x] : 0.0f;
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffff, ss, off);
  if (threadIdx.x == 0) smem[0] = ss;
  __syncthreads();
  float nrm = sqrtf(smem[0]) + eps;
  float inv_n = 1.0f / nrm;
  if (threadIdx.x == 0) inv[row] = inv_n;
  for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
    yr[d] = xr[d] * inv_n;
  }
}

__global__ void l2_norm_bwd_kernel(const float* dy, const float* y,
                                   const float* inv_norm,
                                   float* dx, int64_t N, int64_t D) {
  int64_t row = blockIdx.x;
  if (row >= N) return;
  const float* dyr = dy + row * D;
  const float* yr = y + row * D;
  float* dxr = dx + row * D;
  // y = x / nrm (nrm = ||x|| + eps，保存在 inv_norm = 1/nrm)
  // dx = (dy - y * dot(dy, y)) * inv_norm
  float dot = 0.0f;
  for (int64_t d = threadIdx.x; d < D; d += blockDim.x) dot += dyr[d] * yr[d];
  __shared__ float smem[32];
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffff, dot, off);
  if (lane == 0) smem[warp] = dot;
  __syncthreads();
  int nwarps = (blockDim.x + 31) >> 5;
  dot = (threadIdx.x < nwarps) ? smem[threadIdx.x] : 0.0f;
  for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffff, dot, off);
  if (threadIdx.x == 0) smem[0] = dot;
  __syncthreads();
  float dotv = smem[0];
  float inv = inv_norm[row];
  for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
    dxr[d] = (dyr[d] - yr[d] * dotv) * inv;
  }
}

// ---- QuickGELU ------------------------------------------------------------
__global__ void quick_gelu_fwd_kernel(const float* x, float* y, int64_t n) {
  int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float v = x[i];
    y[i] = v / (1.0f + expf(-1.702f * v));
  }
}

__global__ void quick_gelu_bwd_kernel(const float* dy, const float* x,
                                      float* dx, int64_t n) {
  int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float v = x[i];
    float sig = 1.0f / (1.0f + expf(-1.702f * v));
    float dsig = 1.702f * sig * (1.0f - sig);
    dx[i] = dy[i] * (sig + v * dsig);
  }
}

// ---- custom autograd functions -------------------------------------------
struct L2NormLastDimFn : torch::autograd::Function<L2NormLastDimFn> {
  static torch::Tensor forward(torch::autograd::AutogradContext* ctx,
                               torch::Tensor x, double eps) {
    auto xc = x.contiguous();
    auto xf = xc.scalar_type() == torch::kFloat32 ? xc : xc.to(torch::kFloat32);
    const int64_t N = xf.numel() / xf.size(-1);
    const int64_t D = xf.size(-1);
    auto opts = xf.options();
    auto inv = torch::empty({N}, opts);
    auto y = torch::empty_like(xf);
    if (xf.is_cuda()) {
      auto stream = at::cuda::getCurrentCUDAStream();
      l2_norm_fwd_kernel<<<static_cast<unsigned int>(N), 256, 0, stream>>>(
          xf.data_ptr<float>(), y.data_ptr<float>(), inv.data_ptr<float>(),
          N, D, static_cast<float>(eps));
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
      auto nrm = xf.norm(2, -1, true) + eps;
      y = xf / nrm;
    }
    ctx->save_for_backward({y, inv});
    ctx->saved_data["eps"] = eps;
    return y;
  }
  static torch::autograd::variable_list backward(
      torch::autograd::AutogradContext* ctx,
      torch::autograd::variable_list grad_outputs) {
    auto saved = ctx->get_saved_variables();
    auto y = saved[0];
    auto inv = saved[1];
    auto dy = grad_outputs[0].contiguous();
    if (!y.requires_grad() && !dy.requires_grad()) {
      return {torch::Tensor(), torch::Tensor()};
    }
    const int64_t N = y.numel() / y.size(-1);
    const int64_t D = y.size(-1);
    auto dx = torch::empty_like(y);
    if (y.is_cuda()) {
      auto stream = at::cuda::getCurrentCUDAStream();
      l2_norm_bwd_kernel<<<static_cast<unsigned int>(N), 256, 0, stream>>>(
          dy.data_ptr<float>(), y.data_ptr<float>(), inv.data_ptr<float>(),
          dx.data_ptr<float>(), N, D);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
      auto dot = (dy * y).sum(-1, true);
      dx = (dy - y * dot) * inv;
    }
    // 第二个输入 eps 是 double，不是 Tensor，返回空 Variable
    return {dx, torch::Tensor()};
  }
};

struct QuickGeluFn : torch::autograd::Function<QuickGeluFn> {
  static torch::Tensor forward(torch::autograd::AutogradContext* ctx,
                               torch::Tensor x) {
    auto xc = x.contiguous();
    auto xf = xc.scalar_type() == torch::kFloat32 ? xc : xc.to(torch::kFloat32);
    const int64_t n = xf.numel();
    auto y = torch::empty_like(xf);
    if (xf.is_cuda()) {
      auto stream = at::cuda::getCurrentCUDAStream();
      int block = 256;
      int grid = static_cast<int>((n + block - 1) / block);
      quick_gelu_fwd_kernel<<<grid, block, 0, stream>>>(
          xf.data_ptr<float>(), y.data_ptr<float>(), n);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
      y = xf * torch::sigmoid(1.702 * xf);
    }
    if (xf.requires_grad() || torch::autograd::GradMode::is_enabled()) {
      ctx->save_for_backward({xf});
    }
    return y;
  }
  static torch::autograd::variable_list backward(
      torch::autograd::AutogradContext* ctx,
      torch::autograd::variable_list grad_outputs) {
    auto saved = ctx->get_saved_variables();
    auto x = saved[0];
    auto dy = grad_outputs[0].contiguous();
    const int64_t n = x.numel();
    auto dx = torch::empty_like(x);
    if (x.is_cuda()) {
      auto stream = at::cuda::getCurrentCUDAStream();
      int block = 256;
      int grid = static_cast<int>((n + block - 1) / block);
      quick_gelu_bwd_kernel<<<grid, block, 0, stream>>>(
          dy.data_ptr<float>(), x.data_ptr<float>(), dx.data_ptr<float>(), n);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
      auto sig = torch::sigmoid(1.702 * x);
      auto dsig = 1.702 * sig * (1.0 - sig);
      dx = dy * (sig + x * dsig);
    }
    return {dx};
  }
};

}  // namespace

torch::Tensor l2_normalize_lastdim(const torch::Tensor& x, double eps) {
  if (!torch::autograd::GradMode::is_enabled() || !x.requires_grad()) {
    auto xf = x.to(torch::kFloat32);
    auto nrm = xf.norm(2, -1, true) + eps;
    return xf / nrm;
  }
  return L2NormLastDimFn::apply(x, eps);
}

torch::Tensor quick_gelu(const torch::Tensor& x) {
  if (!torch::autograd::GradMode::is_enabled() || !x.requires_grad()) {
    auto xf = x.to(torch::kFloat32);
    return xf * torch::sigmoid(1.702 * xf);
  }
  return QuickGeluFn::apply(x);
}

}  // namespace cuda_ops
}  // namespace quaddec
