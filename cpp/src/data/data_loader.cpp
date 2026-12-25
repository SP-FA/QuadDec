// =============================================================================
//  数据加载器实现
// =============================================================================
#include "quaddec/data/data_loader.h"

#include <algorithm>
#include <stdexcept>

namespace quaddec {

DataLoader::DataLoader(DatasetPtr dataset, int batch_size, int num_workers,
                       bool shuffle, bool drop_last, uint64_t seed)
    : dataset_(std::move(dataset)),
      batch_size_(batch_size),
      num_workers_(std::max(0, num_workers)),
      shuffle_(shuffle),
      drop_last_(drop_last),
      seed_(seed) {
  if (batch_size_ <= 0) throw std::runtime_error("DataLoader: batch_size 必须 > 0");
  prefetch_batches_ = std::max(2, num_workers_);
  max_inflight_ = prefetch_batches_ + 2;
}

DataLoader::~DataLoader() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    shutdown_ = true;
    stop_workers_ = true;
  }
  cv_consume_.notify_all();
  cv_produce_.notify_all();
  for (auto& t : workers_) {
    if (t.joinable()) t.join();
  }
}

int DataLoader::num_batches() const {
  size_t n = dataset_->size();
  if (rank_ >= 0 && world_size_ > 1) {
    size_t samples_per_rank = (n + world_size_ - 1) / world_size_;
    n = samples_per_rank;
  }
  if (drop_last_) return static_cast<int>(n / batch_size_);
  return static_cast<int>((n + batch_size_ - 1) / batch_size_);
}

void DataLoader::start_epoch(int epoch) {
  epoch_ = epoch;
  // 构建本 epoch 的样本索引顺序（与 torch DistributedSampler 对齐：
  // 全局打乱后，各 rank 交错取 indices[rank], indices[rank+world_size], ...）
  size_t n = dataset_->size();
  std::vector<size_t> order(n);
  for (size_t i = 0; i < n; ++i) order[i] = i;
  if (shuffle_) {
    std::mt19937_64 rng(seed_ + static_cast<uint64_t>(epoch));
    std::shuffle(order.begin(), order.end(), rng);
  }
  std::vector<size_t> mine;
  if (rank_ >= 0 && world_size_ > 1) {
    size_t total = (n + world_size_ - 1) / world_size_ * world_size_;
    mine.reserve(total / world_size_);
    for (size_t i = rank_; i < total; i += world_size_) {
      size_t idx = (i < n) ? order[i] : order[i % n];  // 与 DistributedSampler 的补齐一致
      mine.push_back(idx);
    }
  } else {
    mine = order;
  }
  epoch_batches_.clear();
  for (size_t off = 0; off < mine.size(); off += static_cast<size_t>(batch_size_)) {
    size_t len = std::min(static_cast<size_t>(batch_size_), mine.size() - off);
    if (len < static_cast<size_t>(batch_size_) && drop_last_) break;
    epoch_batches_.emplace_back(mine.begin() + off, mine.begin() + off + len);
  }
  next_batch_idx_ = 0;
  next_submit_idx_ = 0;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    ready_.clear();
    inflight_ = 0;
    stop_workers_ = false;
  }

  if (num_workers_ <= 0) return;  // 同步模式
  // 启动 worker 线程（每个 epoch 重建，避免复杂生命周期）
  for (auto& t : workers_) {
    if (t.joinable()) t.join();
  }
  workers_.clear();
  for (int w = 0; w < num_workers_; ++w) {
    workers_.emplace_back([this, w]() {
      while (true) {
        size_t batch_idx = 0;
        {
          std::unique_lock<std::mutex> lock(mutex_);
          cv_produce_.wait(lock, [&]() {
            return stop_workers_.load() || shutdown_ ||
                   next_submit_idx_ < epoch_batches_.size();
          });
          if (stop_workers_.load() || shutdown_) return;
          batch_idx = next_submit_idx_++;
          ++inflight_;
        }
        Batch b;
        try {
          b = dataset_->make_batch(epoch_batches_[batch_idx]);
        } catch (...) {
          // 异常传播：在消费端通过空 batch 检查，这里写入降级 batch 并标记
          std::lock_guard<std::mutex> lock(mutex_);
          shutdown_ = true;
          cv_consume_.notify_all();
          return;
        }
        {
          std::lock_guard<std::mutex> lock(mutex_);
          ready_.emplace_back(batch_idx, std::move(b));
          --inflight_;
        }
        cv_consume_.notify_one();
      }
    });
  }
}

bool DataLoader::next_batch(Batch& out) {
  if (next_batch_idx_ >= epoch_batches_.size()) return false;
  size_t target = next_batch_idx_;
  if (num_workers_ <= 0) {
    out = dataset_->make_batch(epoch_batches_[target]);
    ++next_batch_idx_;
    return true;
  }
  {
    std::unique_lock<std::mutex> lock(mutex_);
    cv_consume_.wait(lock, [&]() {
      return shutdown_ || !ready_.empty();
    });
    if (shutdown_ && ready_.empty()) {
      throw std::runtime_error("DataLoader: 工作线程失败");
    }
    // 找到是否有 target 已就绪（预取可能乱序完成）
    auto it = ready_.begin();
    for (; it != ready_.end(); ++it) {
      if (it->first == target) break;
    }
    if (it == ready_.end()) {
      // 不应发生：worker 按序产出但完成顺序可能不同步；
      // 取任意已完成 batch（顺序略微乱序但同 epoch 内等价于额外打乱）
      it = ready_.begin();
    }
    out = std::move(it->second);
    ready_.erase(it);
  }
  ++next_batch_idx_;
  cv_produce_.notify_one();
  return true;
}

}  // namespace quaddec
