// =============================================================================
//  损失函数（对应 Python utils/criterions/*）
// =============================================================================
#pragma once

#include "quaddec/core/param_tree.h"
#include "quaddec/models/model.h"
#include "quaddec/utils/config.h"

#include <torch/torch.h>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace quaddec {

torch::Tensor logit_adjust(const torch::Tensor& logits, double tau,
                           const torch::Tensor& freq);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> classification_loss(
    const torch::Tensor& out,
    const torch::Tensor& t_a, const torch::Tensor& t_o, const torch::Tensor& t_c,
    const torch::Tensor& attr_label, const torch::Tensor& obj_label,
    const torch::Tensor& pair_label, double temperature,
    double label_smoothing = 0.0,
    const c10::optional<std::vector<torch::Tensor>>& freqs = c10::nullopt,
    double tau = 1.0);

struct LossResult {
  torch::Tensor total_loss;
  std::vector<std::pair<std::string, torch::Tensor>> items;
  torch::Tensor& get(const std::string& k);
};

class CriterionBase {
 public:
  virtual ~CriterionBase() = default;
  virtual LossResult forward(const ModelOutput& res, const Batch& batch,
                             ModelBase& model) = 0;
  virtual void set_vocab_embeddings(const torch::Tensor& t_a,
                                    const torch::Tensor& t_o,
                                    const torch::Tensor& t_c) {
    vocab_t_a_ = t_a;
    vocab_t_o_ = t_o;
    vocab_t_c_ = t_c;
  }
  void train(bool on = true) { training_ = on; }

 protected:
  torch::Tensor vocab_t_a_, vocab_t_o_, vocab_t_c_;
  bool training_ = true;
};

using CriterionPtr = std::shared_ptr<CriterionBase>;

class CORECriterion : public CriterionBase {
 public:
  explicit CORECriterion(const Config& cfg);
  LossResult forward(const ModelOutput& res, const Batch& batch,
                     ModelBase& model) override;
  void set_logit_adjustment(const torch::Tensor& freq_a,
                            const torch::Tensor& freq_o,
                            const torch::Tensor& freq_c, double tau);
  void set_stage(const std::string& stage) { stage_ = stage; }
  const std::string& stage() const { return stage_; }

 private:
  double temperature_ = 0.07;
  double label_smoothing_ = 0.0;
  double lambda_aux_obj_ = 0.1;
  double memory_bank_gate_scale_ = 0.1;
  std::string stage_ = "stage2";
  bool has_logit_adjust_ = false;
  double tau_ = 1.0;
  torch::Tensor freq_a_, freq_o_, freq_c_;
};

class CSPQCriterion : public CriterionBase {
 public:
  explicit CSPQCriterion(const Config& cfg);
  LossResult forward(const ModelOutput& res, const Batch& batch,
                     ModelBase& model) override;
  void set_attr_type_ids(const std::vector<int64_t>& ids);

 private:
  double temperature_ = 0.07;
  double lambda_type_ = 0.2;
  torch::Tensor attr_type_ids_;
};

/// 按配置创建对应模型的损失函数（扩展点：新模型在此添加分支）。
CriterionPtr make_criterion(const Config& cfg);

}  // namespace quaddec
