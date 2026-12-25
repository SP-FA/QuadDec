// =============================================================================
//  Checkpoint 读写（与 Python train.py save_model 格式兼容）
//
//  保存内容：
//    model_state_dict: dict[str, Tensor]（Python 键名）
//    optimizer_state_dict:（可选，仅保存为张量列表）
//    epoch / best_metric / loss / scheduler 等元信息
//  读取支持 C++ 自身保存的格式与 Python torch.save 的格式。
// =============================================================================
#pragma once

#include "quaddec/models/model.h"
#include "quaddec/utils/torch_io.h"

#include <map>
#include <string>
#include <vector>

namespace quaddec {

struct CheckpointMeta {
  int64_t epoch = -1;
  std::map<std::string, double> best_metric;
  std::map<std::string, std::vector<double>> loss_history;
  std::map<std::string, std::string> extra;
};

struct CheckpointData {
  std::map<std::string, torch::Tensor> state_dict;
  CheckpointMeta meta;
  bool has_optimizer_state = false;
};

/// 保存模型 checkpoint（仅 rank 0 调用）。
void save_checkpoint(const std::string& path, const ModelBase& model,
                     const CheckpointMeta& meta);

/// 读取 checkpoint（自动兼容 Python 与 C++ 保存格式）。
CheckpointData load_checkpoint(const std::string& path);

/// 把 checkpoint 的状态字典加载到模型（只加载名称与形状匹配的项）。
/// 返回 (loaded, skipped)。
std::pair<int64_t, int64_t> apply_state_dict(
    ModelBase& model, const std::map<std::string, torch::Tensor>& sd);

/// 保存记忆库到 checkpoint 路径旁的 memory_bank*.pth（与 Python 命名一致）。
void save_memory_bank_file(const std::string& path,
                           const class PatchMemoryBank& bank, int64_t epoch);
/// 读取记忆库文件并恢复。
void load_memory_bank_file(const std::string& path, class PatchMemoryBank& bank);

}  // namespace quaddec
