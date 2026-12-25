// =============================================================================
//  损失函数实现
// =============================================================================
#include "quaddec/criterions/criterions.h"

#include "quaddec/utils/tensor_utils.h"

#include <stdexcept>

namespace quaddec {

torch::Tensor logit_adjust(const torch::Tensor& logits, double tau,
                           const torch::Tensor& freq) {
  auto prior = freq.to(logits.device()).clamp_min(1e-8);
  return logits + tau * torch::log(prior);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> classification_loss(
    const torch::Tensor& out, const torch::Tensor& t_a, const torch::Tensor& t_o,
    const torch::Tensor& t_c, const torch::Tensor& attr_label,
    const torch::Tensor& obj_label, const torch::Tensor& pair_label,
    double temperature, double label_smoothing,
    const c10::optional<std::vector<torch::Tensor>>& freqs, double tau) {
  auto z_a = out.select(1, 0);
  auto z_o = out.select(1, 1);
  auto z_c = out.select(1, 2);

  auto ce = [&](const torch::Tensor& logits, const torch::Tensor& target,
                int freq_idx) {
    auto lg = logits;
    if (freqs.has_value()) {
      auto prior = freqs->at(freq_idx).to(lg.device()).clamp_min(1e-8);
      lg = lg + tau * torch::log(prior);
    }
    auto loss_fn = torch::nn::CrossEntropyLoss(
        torch::nn::CrossEntropyLossOptions().label_smoothing(label_smoothing));
    return loss_fn->forward(lg, target);
  };
  auto l_a = ce(vocab_logits(z_a, t_a, temperature), attr_label, 0);
  auto l_o = ce(vocab_logits(z_o, t_o, temperature), obj_label, 1);
  auto l_c = ce(vocab_logits(z_c, t_c, temperature), pair_label, 2);
  return {l_a, l_o, l_c};
}

torch::Tensor& LossResult::get(const std::string& k) {
  for (auto& kv : items) {
    if (kv.first == k) return kv.second;
  }
  throw std::runtime_error("LossResult: 没有 key '" + k + "'");
}

// -----------------------------------------------------------------------------
//  CORECriterion
// -----------------------------------------------------------------------------
CORECriterion::CORECriterion(const Config& cfg) {
  temperature_ = cfg.get_double("temperature", 0.07);
  label_smoothing_ = cfg.get_double("label_smoothing", 0.0);
  lambda_aux_obj_ = cfg.get_double("lambda_aux_obj", 0.1);
  memory_bank_gate_scale_ = cfg.get_double("memory_bank_gate_scale", 0.1);
}

void CORECriterion::set_logit_adjustment(const torch::Tensor& freq_a,
                                         const torch::Tensor& freq_o,
                                         const torch::Tensor& freq_c,
                                         double tau) {
  has_logit_adjust_ = true;
  tau_ = tau;
  freq_a_ = freq_a;
  freq_o_ = freq_o;
  freq_c_ = freq_c;
}

LossResult CORECriterion::forward(const ModelOutput& res, const Batch& batch,
                                    ModelBase& model) {
  const auto device = res.output_v.device();
  auto attr_label = batch.attr_label.to(device);
  auto obj_label = batch.obj_label.to(device);
  auto pair_label = batch.pair_label.to(device);

  torch::Tensor t_a = res.has_vocab_text ? res.vocab_t_a : vocab_t_a_;
  torch::Tensor t_o = res.has_vocab_text ? res.vocab_t_o : vocab_t_o_;
  torch::Tensor t_c = res.has_vocab_text ? res.vocab_t_c : vocab_t_c_;

  const bool is_stage1 = stage_ == "stage1";

  c10::optional<std::vector<torch::Tensor>> freqs = c10::nullopt;
  if (has_logit_adjust_) {
    freqs = std::vector<torch::Tensor>{freq_a_, freq_o_, freq_c_};
  }
  auto [la, lo, lc] = classification_loss(
      res.output_v, t_a, t_o, t_c, attr_label, obj_label, pair_label,
      temperature_, label_smoothing_, freqs, tau_);

  // 记忆库一致性（mb_bias 由 engine 在 no_grad 下计算）
  auto mb_bias = res.mb_bias;
  if (mb_bias.defined() && !is_stage1) {
    auto z_c = res.output_v.select(1, 2);
    auto logits_c = vocab_logits(z_c, t_c, temperature_);
    if (has_logit_adjust_) {
      logits_c = logit_adjust(logits_c, tau_, freq_c_);
    }
    auto gate = 1.0 + memory_bank_gate_scale_ * torch::tanh(mb_bias);
    auto loss_fn = torch::nn::CrossEntropyLoss();
    lc = loss_fn->forward(logits_c * gate, pair_label);
  }

  // Stage 1 辅助物体损失
  torch::Tensor aux_lo = torch::zeros({}, torch::TensorOptions().device(device));
  if (is_stage1 && res.aux_o.defined()) {
    auto aux_logits = vocab_logits(res.aux_o, t_o, temperature_);
    auto loss_fn = torch::nn::CrossEntropyLoss();
    aux_lo = loss_fn->forward(aux_logits, obj_label);
  }

  torch::Tensor total;
  if (is_stage1) {
    total = lo + lambda_aux_obj_ * aux_lo;
  } else {
    total = la + lo + lc;
  }

  LossResult out;
  out.total_loss = total;
  auto zero_like = [&](const torch::Tensor& t) { return torch::zeros_like(t); };
  out.items.emplace_back("loss_attr", is_stage1 ? zero_like(la) : la);
  out.items.emplace_back("loss_obj", lo);
  out.items.emplace_back("loss_comp", is_stage1 ? zero_like(lc) : lc);
  out.items.emplace_back("loss_aux_obj", aux_lo);
  out.items.emplace_back("total_loss", total);
  return out;
}

// -----------------------------------------------------------------------------
//  CSPQCriterion
// -----------------------------------------------------------------------------
CSPQCriterion::CSPQCriterion(const Config& cfg) {
  temperature_ = cfg.get_double("temperature", 0.07);
  lambda_type_ = cfg.get_double("lambda_type", 0.2);
}

void CSPQCriterion::set_attr_type_ids(const std::vector<int64_t>& ids) {
  attr_type_ids_ = torch::tensor(ids, torch::dtype(torch::kLong));
}

LossResult CSPQCriterion::forward(const ModelOutput& res, const Batch& batch,
                                    ModelBase& model) {
  const auto device = res.output_v.device();
  auto attr_label = batch.attr_label.to(device);
  auto obj_label = batch.obj_label.to(device);
  auto pair_label = batch.pair_label.to(device);
  torch::Tensor t_a = res.has_vocab_text ? res.vocab_t_a : vocab_t_a_;
  torch::Tensor t_o = res.has_vocab_text ? res.vocab_t_o : vocab_t_o_;
  torch::Tensor t_c = res.has_vocab_text ? res.vocab_t_c : vocab_t_c_;
  auto [la, lo, lc] = classification_loss(
      res.output_v, t_a, t_o, t_c, attr_label, obj_label, pair_label,
      temperature_);
  auto type_ids = attr_type_ids_.to(device);
  auto target = type_ids.index_select(0, attr_label);
  auto loss_fn = torch::nn::CrossEntropyLoss();
  auto lt = loss_fn->forward(res.type_logits.squeeze(1), target);
  LossResult out;
  out.total_loss = la + lo + lc + lambda_type_ * lt;
  out.items.emplace_back("loss_attr", la);
  out.items.emplace_back("loss_obj", lo);
  out.items.emplace_back("loss_comp", lc);
  out.items.emplace_back("loss_type", lt);
  out.items.emplace_back("total_loss", out.total_loss);
  return out;
}

}  // namespace quaddec

namespace quaddec {

CriterionPtr make_criterion(const Config& cfg) {
  std::string name = cfg.get_string("model_name", "core");
  if (name == "core") {
    return std::make_shared<CORECriterion>(cfg);
  }
  if (name == "cspq") {
    return std::make_shared<CSPQCriterion>(cfg);
  }
  throw std::runtime_error("make_criterion: 未知 model_name '" + name + "'");
}

}  // namespace quaddec
