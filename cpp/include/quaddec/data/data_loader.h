// =============================================================================
//  数据加载器：多线程预取 + 打乱 + 分布式分片
//
//  设计要点（性能）：
//    * 工作线程负责图像解码 / 增强 / 归一化（CPU 密集），主线程只消费已组装
//      好的 batch（张量已固定），避免主训练线程被图像 I/O 阻塞。
//    * 每个线程独立的 ImageTransform，按 batch 顺序返回。
//    * 使用 std::mutex + condition_variable 的简单有界队列（预取 N 个 batch）。
// =============================================================================
#pragma once

#include "quaddec/data/dataset.h"

#include <atomic>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

namespace quaddec {

class DataLoader {
 public:
  /// Args:
  ///   dataset:       数据集
  ///   batch_size:    每步 batch（本 rank）
  ///   num_workers:   工作线程数（0 = 主线程同步加载）
  ///   shuffle:       是否在每个 epoch 打乱
  ///   drop_last:     丢弃最后不足一个 batch 的样本
  ///   seed:          打乱种子（配合 rank 与 epoch）
  DataLoader(DatasetPtr dataset, int batch_size, int num_workers,
             bool shuffle, bool drop_last, uint64_t seed = 1234);

  ~DataLoader();

  /// 设置本 rank 的分布式信息（rank < 0 表示不做分片）。
  void set_distributed(int rank, int world_size) {
    rank_ = rank;
    world_size_ = std::max(1, world_size);
  }

  /// 总 batch 数（本 rank）。
  int num_batches() const;

  /// 开始一个 epoch：打乱 + 按 rank 切分并启动预取。
  void start_epoch(int epoch);

  /// 取下个 batch；epoch 结束时返回 false。
  bool next_batch(Batch& out);

  /// 本 epoch 的 batch 总数（start_epoch 后有效）。
  int epoch_num_batches() const { return static_cast<int>(epoch_batches_.size()); }

 private:
  void worker_loop(int worker_id, std::vector<size_t> indices);

  DatasetPtr dataset_;
  int batch_size_;
  int num_workers_;
  bool shuffle_;
  bool drop_last_;
  uint64_t seed_;
  int epoch_ = 0;
  int rank_ = -1;
  int world_size_ = 1;

  // 本 epoch 的 batch 索引序列（每个 batch 是一个 sample 索引列表）
  std::vector<std::vector<size_t>> epoch_batches_;
  size_t next_batch_idx_ = 0;        // 下一个要产出的 batch
  size_t next_submit_idx_ = 0;       // 下一个要提交给 worker 的 batch

  // 预取队列
  std::mutex mutex_;
  std::condition_variable cv_produce_;
  std::condition_variable cv_consume_;
  std::deque<std::pair<size_t, Batch>> ready_;  // (batch_idx, batch)
  bool shutdown_ = false;
  int prefetch_batches_ = 4;
  int max_inflight_ = 8;

  std::vector<std::thread> workers_;
  std::atomic<bool> stop_workers_{false};
  std::atomic<int> inflight_{0};
};

}  // namespace quaddec
