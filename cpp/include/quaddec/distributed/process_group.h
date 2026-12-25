// =============================================================================
//  分布式通信层（单进程多线程 NCCL）
//
//  设计：整个训练在单个进程内启动 world_size 个训练线程，每个线程绑定一张
//  GPU（cudaSetDevice），持有独立的模型副本（DDP 风格数据并行）。梯度与
//  评估结果通过 NCCL 通信器交换。相比 FSDP 参数分片，DDP 全副本在 24GB 显存
//  下可容纳 ViT-L/14（~1.7GB 参数 + 激活），且实现简单、通信更少。
//
//  NCCL 通信器：
//    * 主线程生成 uniqueId 后按值传递给各训练线程，线程内 cudaSetDevice 后
//      调用 torch::cuda::nccl::comm_init_rank 建立同一通信域。
//    * world_size == 1 时 Comm 为 no-op，不初始化 NCCL。
// =============================================================================
#pragma once

#include <torch/torch.h>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace quaddec {

class Comm {
 public:
  /// 创建通信器。当 world_size <= 1 时为 no-op 实例。
  /// unique_id 为 NCCL 生成的 128 字节标识（仅 world_size > 1 使用）。
  Comm(int rank, int world_size, const std::string& unique_id = "");
  ~Comm();

  Comm(const Comm&) = delete;
  Comm& operator=(const Comm&) = delete;

  int rank() const { return rank_; }
  int world_size() const { return world_size_; }
  bool initialized() const { return world_size_ > 1; }

  /// 生成 NCCL unique id（128 字节字符串），由 rank 0 调用后广播给其它 rank。
  static std::string make_unique_id();

  /// 对张量做原地 SUM all_reduce。
  void allreduce_sum(torch::Tensor& tensor);
  /// 对张量做原地 AVG all_reduce（sum / world_size）。
  void allreduce_avg(torch::Tensor& tensor);
  /// 对张量做原地 MAX all_reduce。
  void allreduce_max(torch::Tensor& tensor);
  /// 广播张量（src rank 的值覆盖所有 rank）。
  void broadcast(torch::Tensor& tensor, int src = 0);
  /// 将每个 rank 的张量拼接后收集到输出列表（各输入需同形状）。
  void allgather(const std::vector<torch::Tensor>& inputs,
                 std::vector<torch::Tensor>& outputs);
  /// 同步所有 rank。
  void barrier();

  /// 内部通信器句柄（opaque）。
  void* raw_comm() const { return comm_; }

 private:
  int rank_ = 0;
  int world_size_ = 1;
  void* comm_ = nullptr;  // opaque ncclComm_t（避免头文件暴露 nccl.h）
};

}  // namespace quaddec
