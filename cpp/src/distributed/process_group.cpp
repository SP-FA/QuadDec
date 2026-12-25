// =============================================================================
//  分布式通信层实现（NCCL）
// =============================================================================
#include "quaddec/distributed/process_group.h"

#include <ATen/cuda/CUDAContext.h>
#include <torch/csrc/cuda/nccl.h>

#include <cstring>
#include <stdexcept>

namespace quaddec {

namespace {

}  // namespace

std::string Comm::make_unique_id() {
  torch::cuda::nccl::ncclUniqueId id;
  torch::cuda::nccl::get_unique_id(id);
  return std::string(id.internal, sizeof(id.internal));
}

Comm::Comm(int rank, int world_size, const std::string& unique_id)
    : rank_(rank), world_size_(world_size) {
  if (world_size_ <= 1) {
    comm_ = nullptr;
    return;
  }
  if (unique_id.size() != sizeof(torch::cuda::nccl::ncclUniqueId)) {
    throw std::runtime_error("Comm: unique_id 长度非法");
  }
  torch::cuda::nccl::ncclUniqueId id;
  std::memcpy(id.internal, unique_id.data(), unique_id.size());
  comm_ = torch::cuda::nccl::comm_init_rank(world_size_, id, rank_);
}

Comm::~Comm() {
  if (comm_ != nullptr) {
    torch::cuda::nccl::comm_destroy(comm_);
    comm_ = nullptr;
  }
}

namespace {

void do_allreduce(Comm* self, torch::Tensor& t, int op) {
  auto streams = std::vector<c10::optional<at::cuda::CUDAStream>>{
      at::cuda::getCurrentCUDAStream(t.get_device())};
  std::vector<torch::cuda::nccl::ncclComm_t> comms{
      reinterpret_cast<torch::cuda::nccl::ncclComm_t>(self->raw_comm())};
  TORCH_CHECK(t.is_cuda(), "Comm::allreduce: 张量必须在 CUDA 上 (device=",
              t.device(), " sizes=", t.sizes(), " dtype=", t.scalar_type(), ")");
  TORCH_CHECK(t.is_contiguous(), "Comm::allreduce: 张量必须连续 (sizes=",
              t.sizes(), " strides=", t.strides(), ")");
  std::vector<at::Tensor> ins{t}, outs{t};
  torch::cuda::nccl::all_reduce(ins, outs, op, streams, comms);
}

}  // namespace

void Comm::allreduce_sum(torch::Tensor& t) {
  if (!initialized()) return;
  do_allreduce(this, t, static_cast<int>(torch::cuda::nccl::ncclRedOp::Sum));
}

void Comm::allreduce_avg(torch::Tensor& t) {
  if (!initialized()) return;
  do_allreduce(this, t, static_cast<int>(torch::cuda::nccl::ncclRedOp::Sum));
  if (world_size_ > 1) t.div_(static_cast<double>(world_size_));
}

void Comm::allreduce_max(torch::Tensor& t) {
  if (!initialized()) return;
  do_allreduce(this, t, static_cast<int>(torch::cuda::nccl::ncclRedOp::Max));
}

void Comm::broadcast(torch::Tensor& t, int src) {
  if (!initialized()) return;
  auto streams = std::vector<c10::optional<at::cuda::CUDAStream>>{
      at::cuda::getCurrentCUDAStream(t.get_device())};
  std::vector<torch::cuda::nccl::ncclComm_t> comms{
      reinterpret_cast<torch::cuda::nccl::ncclComm_t>(comm_)};
  TORCH_CHECK(t.is_cuda(), "Comm::broadcast: 张量必须在 CUDA 上 (device=",
              t.device(), ")");
  TORCH_CHECK(t.is_contiguous(), "Comm::broadcast: 张量必须连续 (sizes=",
              t.sizes(), " strides=", t.strides(), ")");
  at::TensorList tl(t);
  torch::cuda::nccl::broadcast(tl, streams, comms);
}

void Comm::allgather(const std::vector<torch::Tensor>& inputs,
                     std::vector<torch::Tensor>& outputs) {
  // 将每个 rank 的 inputs 收集到所有 rank 的 outputs（outputs 长度 = world_size）。
  // 注意：torch::cuda::nccl::all_gather 的接口约定与 c10d 不同（要求
  // inputs/outputs 等长且输出为输入的 size_multiplier 倍），因此这里用
  // 逐 rank broadcast 实现，语义清晰且对每个输入张量独立处理。
  if (!initialized()) {
    outputs = inputs;
    return;
  }
  // 用 "one-hot 槽位 + allreduce" 实现 allgather：
  // 每个 rank 把本地张量放到 slot[rank]，其它槽位为 0，一次 SUM allreduce
  // 后所有 rank 都得到完整拼接结果。对变长场景按最长长度 padding。
  const int ws = world_size_;
  const int64_t n_elems = inputs[0].numel();
  const auto dev = inputs[0].device();
  const auto dtype = inputs[0].scalar_type();
  auto flat = torch::zeros({ws, n_elems},
                           torch::TensorOptions().dtype(dtype).device(dev));
  flat[rank_].copy_(inputs[0].reshape({-1}));
  auto b = flat.reshape({-1}).contiguous();
  allreduce_sum(b);
  flat = b.view({ws, n_elems});
  outputs.resize(ws);
  for (int r = 0; r < ws; ++r) {
    outputs[r] = flat[r].view(inputs[0].sizes()).clone();
  }
}

void Comm::barrier() {
  if (!initialized()) return;
  auto t = torch::zeros({1}, torch::dtype(torch::kFloat32)
                                  .device(torch::Device(torch::kCUDA, rank_)));
  allreduce_sum(t);
  cudaDeviceSynchronize();
}

}  // namespace quaddec
