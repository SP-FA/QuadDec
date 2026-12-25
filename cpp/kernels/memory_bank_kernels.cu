// =============================================================================
//  记忆库 & Patch 选择相关 CUDA kernels
// =============================================================================
#include "quaddec/ops/cuda_kernels.h"

#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cmath>

namespace quaddec {
namespace cuda_ops {

namespace {

__device__ __forceinline__ float block_reduce_min(float v) {
  __shared__ float smem[32];
  int lane = threadIdx.x & 31;
  int warp = threadIdx.x >> 5;
  for (int off = 16; off > 0; off >>= 1) v = fminf(v, __shfl_down_sync(0xffffffff, v, off));
  if (lane == 0) smem[warp] = v;
  __syncthreads();
  int nwarps = (blockDim.x + 31) >> 5;
  v = (threadIdx.x < nwarps) ? smem[threadIdx.x] : INFINITY;
  for (int off = 16; off > 0; off >>= 1) v = fminf(v, __shfl_down_sync(0xffffffff, v, off));
  if (threadIdx.x == 0) smem[0] = v;
  __syncthreads();
  return smem[0];
}

__device__ __forceinline__ float block_reduce_max(float v) {
  __shared__ float smem[32];
  int lane = threadIdx.x & 31;
  int warp = threadIdx.x >> 5;
  for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffff, v, off));
  if (lane == 0) smem[warp] = v;
  __syncthreads();
  int nwarps = (blockDim.x + 31) >> 5;
  v = (threadIdx.x < nwarps) ? smem[threadIdx.x] : -INFINITY;
  for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffff, v, off));
  if (threadIdx.x == 0) smem[0] = v;
  __syncthreads();
  return smem[0];
}

__device__ __forceinline__ float block_reduce_sum(float v) {
  __shared__ float smem[32];
  int lane = threadIdx.x & 31;
  int warp = threadIdx.x >> 5;
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
  if (lane == 0) smem[warp] = v;
  __syncthreads();
  int nwarps = (blockDim.x + 31) >> 5;
  v = (threadIdx.x < nwarps) ? smem[threadIdx.x] : 0.0f;
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
  if (threadIdx.x == 0) smem[0] = v;
  __syncthreads();
  return smem[0];
}

/// 每个 block 处理一个样本：计算末层 min/max/absmean、k、top-k mask 并平铺。
__global__ void threshold_mask_kernel(
    const float* __restrict__ scores, uint8_t* __restrict__ mask,
    int64_t* __restrict__ k_out, uint8_t* __restrict__ degen_out,
    int64_t B, int64_t total, int64_t n, int64_t n_layers,
    float threshold, int64_t k_min, double k_max_ratio, float eps) {
  int64_t b = blockIdx.x;
  if (b >= B) return;
  const float* last = scores + b * total + (total - n);
  int64_t last_base = total - n;

  // 1) min / max / absmean
  float lmin = INFINITY, lmax = -INFINITY, lsum = 0.0f;
  for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
    float v = last[i];
    lmin = fminf(lmin, v);
    lmax = fmaxf(lmax, v);
    lsum += fabsf(v);
  }
  lmin = block_reduce_min(lmin);
  lmax = block_reduce_max(lmax);
  lsum = block_reduce_sum(lsum);
  float rng = lmax - lmin;
  float scale = lsum / static_cast<float>(n);
  uint8_t degen = (rng < eps * (scale + 1e-6f)) ? 1 : 0;

  int64_t k_max = static_cast<int64_t>(ceil(static_cast<double>(n) * k_max_ratio));
  if (k_max < 1) k_max = 1;
  if (k_max > n) k_max = n;
  // 2) count(s_norm > threshold)
  int64_t cnt = 0;
  float denom = fmaxf(rng, 1e-9f);
  for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
    float sn = (last[i] - lmin) / denom;
    if (sn > threshold) ++cnt;
  }
  // block reduce cnt as float
  float cnt_f = block_reduce_sum(static_cast<float>(cnt));
  int64_t count = static_cast<int64_t>(cnt_f + 0.5f);
  int64_t k = count;
  if (k < k_min) k = k_min;
  if (k > k_max) k = k_max;
  if (degen) k = k_max;
  if (threadIdx.x == 0) {
    k_out[b] = k;
    degen_out[b] = degen;
  }

  // 3) top-k by descending score（rank 统计法，O(n^2/blockDim)）
  //    mask49[i] = (number of j with s_j > s_i or (s_j==s_i and j<i)) < k
  //    将 mask 写入最后一层位置，再平铺到所有层。
  for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
    float si = last[i];
    int64_t rank = 0;
    for (int64_t j = 0; j < n; ++j) {
      float sj = last[j];
      if (sj > si || (sj == si && j < i)) ++rank;
    }
    uint8_t picked = (rank < k) ? 1 : 0;
    // 写入平铺后的所有层（相同位置）
    for (int64_t l = 0; l < n_layers; ++l) {
      mask[b * total + l * n + i] = picked;
    }
  }
  (void)last_base;
}

__global__ void row_zscore_kernel(const float* __restrict__ x,
                                  const uint8_t* __restrict__ valid,
                                  float* __restrict__ out,
                                  int64_t B, int64_t C) {
  int64_t b = blockIdx.x;
  if (b >= B) return;
  const float* row = x + b * C;
  float* orow = out + b * C;
  __shared__ float mean_s, var_s;
  // 统计有效类别数、均值
  float sum = 0.0f, cnt = 0.0f;
  for (int64_t c = threadIdx.x; c < C; c += blockDim.x) {
    if (valid[c]) {
      sum += row[c];
      cnt += 1.0f;
    }
  }
  sum = block_reduce_sum(sum);
  cnt = block_reduce_sum(cnt);
  float denom = fmaxf(cnt, 1.0f);
  float mean = sum / denom;
  float var = 0.0f;
  for (int64_t c = threadIdx.x; c < C; c += blockDim.x) {
    if (valid[c]) {
      float d = row[c] - mean;
      var += d * d;
    }
  }
  var = block_reduce_sum(var) / denom;
  float std = fmaxf(sqrtf(fmaxf(var, 0.0f)), 1e-6f);
  for (int64_t c = threadIdx.x; c < C; c += blockDim.x) {
    orow[c] = (row[c] - mean) / std;
  }
  (void)mean_s; (void)var_s;
}

/// 对一个 (b, c) 元素：对 K 个 patch 按 pw 加权平均，再乘 lw 累加到 acc。
__global__ void bank_layer_accum_kernel(
    const float* __restrict__ s, const float* __restrict__ pw,
    const float* __restrict__ lw, float* __restrict__ acc,
    float* __restrict__ w_sum,
    int64_t B, int64_t K, int64_t C, bool has_pw, bool has_lw) {
  int64_t b = blockIdx.x;
  int64_t c = blockIdx.y * blockDim.x + threadIdx.x;
  if (b >= B || c >= C) return;
  float wsum = 0.0f;
  float val = 0.0f;
  if (has_pw) {
    for (int64_t k = 0; k < K; ++k) {
      float w = pw[b * K + k];
      val += w * s[(b * K + k) * C + c];
      wsum += w;
    }
    val /= fmaxf(wsum, 1e-6f);
  } else {
    for (int64_t k = 0; k < K; ++k) {
      val += s[(b * K + k) * C + c];
    }
    val /= static_cast<float>(K);
  }
  float wl = has_lw ? lw[b] : 1.0f;
  acc[b * C + c] += val * wl;
  if (c == 0) w_sum[b] += wl;
}

}  // namespace

void last_layer_threshold_mask(
    torch::Tensor& mask, torch::Tensor& k, torch::Tensor& degenerate,
    const torch::Tensor& scores, int64_t n_per_layer,
    double threshold, int64_t k_min, double k_max_ratio, double eps) {
  TORCH_CHECK(scores.is_cuda(), "threshold_mask: scores 必须在 GPU 上");
  TORCH_CHECK(scores.dim() == 2, "threshold_mask: scores 需要 [B, L*n]");
  const int64_t B = scores.size(0);
  const int64_t total = scores.size(1);
  const int64_t n = n_per_layer;
  const int64_t n_layers = total / n;
  TORCH_CHECK(total % n == 0, "threshold_mask: total 不能被 n_per_layer 整除");

  auto f_scores = scores.to(torch::kFloat32).contiguous();
  mask = torch::empty({B, total}, torch::TensorOptions()
                                       .dtype(torch::kBool)
                                       .device(scores.device()));
  k = torch::empty({B}, torch::TensorOptions().dtype(torch::kInt64).device(scores.device()));
  degenerate = torch::empty({B}, torch::TensorOptions()
                                     .dtype(torch::kBool)
                                     .device(scores.device()));

  auto stream = at::cuda::getCurrentCUDAStream();
  threshold_mask_kernel<<<static_cast<unsigned int>(B), 256, 0, stream>>>(
      f_scores.data_ptr<float>(),
      reinterpret_cast<uint8_t*>(mask.data_ptr<bool>()),
      k.data_ptr<int64_t>(),
      reinterpret_cast<uint8_t*>(degenerate.data_ptr<bool>()),
      B, total, n, n_layers, static_cast<float>(threshold), k_min,
      k_max_ratio, static_cast<float>(eps));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor bank_row_zscore(const torch::Tensor& x, const torch::Tensor& valid) {
  if (!x.is_cuda()) {
    // CPU 回退
    auto denom = valid.sum().clamp_min(1.0);
    auto vf = valid.to(x.dtype()).unsqueeze(0);
    auto mean = (x * vf).sum(-1, true) / denom;
    auto var = (((x - mean) * (x - mean)) * vf).sum(-1, true) / denom;
    return (x - mean) / var.clamp_min(0.0).sqrt().clamp_min(1e-6);
  }
  auto xf = x.to(torch::kFloat32).contiguous();
  auto vf = valid.to(torch::kBool).contiguous();
  auto out = torch::empty_like(xf);
  const int64_t B = xf.size(0);
  const int64_t C = xf.size(1);
  auto stream = at::cuda::getCurrentCUDAStream();
  row_zscore_kernel<<<static_cast<unsigned int>(B), 256, 0, stream>>>(
      xf.data_ptr<float>(),
      reinterpret_cast<const uint8_t*>(vf.data_ptr<bool>()),
      out.data_ptr<float>(), B, C);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

void bank_layer_accum(torch::Tensor& acc, torch::Tensor& w_sum,
                      const torch::Tensor& s, const torch::Tensor& pw,
                      const torch::Tensor& lw) {
  TORCH_CHECK(s.is_cuda(), "bank_layer_accum: 需要 GPU 张量");
  const int64_t B = s.size(0);
  const int64_t K = s.size(1);
  const int64_t C = s.size(2);
  auto sf = s.to(torch::kFloat32).contiguous();
  auto pwc = pw.to(torch::kFloat32).contiguous();
  auto lwc = lw.to(torch::kFloat32).contiguous();
  int block = 128;
  dim3 grid(static_cast<unsigned int>(B),
            static_cast<unsigned int>((C + block - 1) / block));
  auto stream = at::cuda::getCurrentCUDAStream();
  bank_layer_accum_kernel<<<grid, block, 0, stream>>>(
      sf.data_ptr<float>(), pwc.data_ptr<float>(), lwc.data_ptr<float>(),
      acc.data_ptr<float>(), w_sum.data_ptr<float>(), B, K, C, true, true);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace cuda_ops
}  // namespace quaddec
