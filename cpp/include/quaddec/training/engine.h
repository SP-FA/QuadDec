// =============================================================================
//  训练/评估引擎（对应 Python utils/engine.py）
//
//  负责：
//    * train_one_epoch: 前向、记忆库偏置注入、损失、反向、梯度同步、优化器步进
//    * evaluate: 收集所有 rank 的 logits 并计算 CZSL 指标；记忆库并行读数
//    * stage1_evaluate: Stage 1 的轻量评估（仅 o_head_acc）
//    * 记忆库辅助函数：top-K patch 选择、权重计算、偏置查询与累积
// =============================================================================
#pragma once

#include "quaddec/criterions/criterions.h"
#include "quaddec/data/data_loader.h"
#include "quaddec/distributed/process_group.h"
#include "quaddec/training/fused_adamw.h"
#include "quaddec/models/model.h"
#include "quaddec/ops/memory_bank.h"
#include "quaddec/training/evaluator.h"
#include "quaddec/utils/config.h"

#include <map>
#include <memory>
#include <string>
#include <vector>

namespace quaddec {

/// 记忆库计算偏置所需的辅助数据。
struct MemoryBankStats {
  bool active = false;
  std::unique_ptr<PatchMemoryBank> bank;
  torch::Tensor train_id_pair;
};

/// 记忆库偏置计算（query before update，固定顺序）。
/// args:
///   res: 模型输出（含 per-layer patch 数据）
///   all_id_pair: [n_pairs, 2]
///   cfg: 配置
///   bank: 记忆库
///   gt_attr / gt_obj: 可选，有则用 GT 标签累积
///   pred_attr / pred_obj: 可选，无 GT 时用预测标签累积（评估模式）
///   update: 是否把当前 batch 累加进库
/// Returns: (bias [B,P], valid [P])
std::pair<torch::Tensor, torch::Tensor> compute_mb_bias(
    const ModelOutput& res, const torch::Tensor& all_id_pair,
    const Config& cfg, PatchMemoryBank& bank,
    const c10::optional<torch::Tensor>& gt_attr,
    const c10::optional<torch::Tensor>& gt_obj,
    const c10::optional<torch::Tensor>& pred_attr,
    const c10::optional<torch::Tensor>& pred_obj,
    bool update);

/// 一个 epoch 的训练循环。返回 epoch 平均 loss（按 loss 名）。
std::map<std::string, double> train_one_epoch(
    ModelBase& model, CriterionBase& criterion,
    FusedAdamW& optimizer, DataLoader& loader, Comm& comm,
    const Config& cfg, int epoch, const std::string& rank_log_prefix,
    torch::ScalarType amp_dtype, bool use_amp,
    PatchMemoryBank* memory_bank = nullptr,
    const c10::optional<torch::Tensor>& train_id_pair = c10::nullopt);

/// 评估循环：返回统计指标（仅 rank 0 有效，其它 rank 返回空 stats）。
EvalStats evaluate(
    ModelBase& model, Evaluator& evaluator, DataLoader& loader, Comm& comm,
    const Config& cfg, int rank, const std::string& epoch_label,
    const torch::Tensor& all_id_pair,
    PatchMemoryBank* external_bank = nullptr,
    int64_t epoch = 0);

/// Stage 1 轻量评估：只计算 o_head_acc。
EvalStats stage1_evaluate(ModelBase& model, Evaluator& evaluator,
                          DataLoader& loader, Comm& comm, const Config& cfg,
                          int rank, const std::string& epoch_label,
                          int64_t epoch = 0);

/// 使用 amp autocast 的执行作用域（CUDA 上启用 fp16 autocast）。
class AutoCastScope {
 public:
  AutoCastScope(bool enabled, torch::ScalarType dtype);
  ~AutoCastScope();
 private:
  bool enabled_ = false;
  bool prev_ = false;
  torch::ScalarType prev_dtype_ = torch::kFloat16;
};

}  // namespace quaddec
