// =============================================================================
//  评估器实现（CZSL 指标：AUC / Seen / Unseen / HM / head acc）
// =============================================================================
#include "quaddec/training/evaluator.h"

#include "quaddec/utils/tensor_utils.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace quaddec {

const std::vector<std::string> kEvalMetricKeys = {
    "AUC", "HM", "Seen", "Unseen", "a_acc", "o_acc",
    "a_head_acc", "o_head_acc", "c_head_acc", "cls_head_acc"};

Evaluator::Evaluator(const Vocab& vocab, const torch::Tensor& seen_mask,
                     const torch::Tensor& close_mask, const Config& cfg,
                     torch::Device device)
    : all_id_pair_(vocab.all_id_pair.to(device)),
      seen_mask_(seen_mask.to(device)),
      close_mask_(close_mask.to(device)),
      vocab_(vocab),
      cfg_(cfg),
      device_(device) {
  temperature_ = cfg.get_double("temperature", 0.07);
  // 计算每个 pair 是否 seen（用于 Seen/Unseen 划分）
  const auto& pairs = vocab_.all_pair.id2str;
  is_seen_.resize(pairs.size());
  for (size_t i = 0; i < pairs.size(); ++i) {
    is_seen_[i] = vocab_.train_pair.set.count(pairs[i]) > 0;
  }
}

void Evaluator::set_vocab_embeddings(const torch::Tensor& t_a,
                                     const torch::Tensor& t_o,
                                     const torch::Tensor& t_c) {
  vocab_t_a_ = t_a.to(device_);
  vocab_t_o_ = t_o.to(device_);
  vocab_t_c_ = t_c.to(device_);
}

FinalLogits Evaluator::final_logits(const ModelOutput& res) {
  auto output_v = res.output_v;
  auto a = output_v.select(1, 0);
  auto o = output_v.select(1, 1);
  auto c = output_v.select(1, 2);
  auto t_a = res.has_vocab_text ? res.vocab_t_a.to(device_) : vocab_t_a_;
  auto t_o = res.has_vocab_text ? res.vocab_t_o.to(device_) : vocab_t_o_;
  auto t_c = res.has_vocab_text ? res.vocab_t_c.to(device_) : vocab_t_c_;

  auto logits_a = vocab_logits(a, t_a, temperature_);
  auto logits_o = vocab_logits(o, t_o, temperature_);
  auto logits_c = vocab_logits(c, t_c, temperature_);
  auto logits_c_head = logits_c.clone();

  torch::Tensor logits_pair;
  if (res.img_cls.defined()) {
    logits_pair = vocab_logits(res.img_cls, t_c, temperature_);
  }

  auto pred_a = torch::softmax(logits_a, -1);
  auto pred_o = torch::softmax(logits_o, -1);
  double w_a = cfg_.get_double("a_infer_weight", 1.0);
  double w_o = cfg_.get_double("o_infer_weight", 1.0);
  auto ids_a = all_id_pair_.select(1, 0);
  auto ids_o = all_id_pair_.select(1, 1);
  torch::Tensor a_post = w_a != 0.0 ? pred_a.index_select(1, ids_a) * w_a
                                    : torch::ones({}, pred_a.options());
  torch::Tensor o_post = w_o != 0.0 ? pred_o.index_select(1, ids_o) * w_o
                                    : torch::ones({}, pred_o.options());
  double c_w = cfg_.get_double("c_infer_weight", 0.1);
  logits_c = logits_c * c_w + a_post * o_post;

  double wise_alpha = cfg_.get_double("wise_ft_alpha", 1.0);
  if (logits_pair.defined() && wise_alpha < 1.0) {
    logits_c = wise_alpha * logits_c + (1.0 - wise_alpha) * logits_pair;
  }
  double cls_w = cfg_.get_double("cls_infer_weight", 0.0);
  if (logits_pair.defined()) {
    logits_c = logits_c + logits_pair * cls_w;
  }
  FinalLogits out;
  out.pair = logits_c;
  out.attr = logits_a;
  out.obj = logits_o;
  out.comp_head = logits_c_head;
  out.pair_cls = logits_pair;
  return out;
}

std::pair<Evaluator::Prediction, Evaluator::Prediction>
Evaluator::generate_predictions(torch::Tensor logits, float bias, int64_t topk) {
  const int64_t B = logits.size(0);
  auto orig = logits.clone();
  // seen mask 重复到 batch 维度；对非 seen 加 bias（统一搬到 logits 所在设备）
  auto seen = seen_mask_.to(logits.device()).unsqueeze(0).expand({B, -1});
  logits = logits + (~seen).to(logits.dtype()) * bias;

  auto close = close_mask_.to(logits.device()).unsqueeze(0).expand({B, -1});
  auto closed = logits.clone();
  closed = closed.masked_fill(~close, -1e10);
  auto closed_orig = orig.masked_fill(~close, -1e10);

  auto all_id = all_id_pair_.to(logits.device());
  auto topk_of = [&](const torch::Tensor& lg) {
    auto topk_res = lg.topk(topk, -1);
    auto idx = std::get<1>(topk_res).contiguous().view({-1});
    auto attr = all_id.index_select(0, idx).select(1, 0).view({-1, topk});
    auto obj = all_id.index_select(0, idx).select(1, 1).view({-1, topk});
    return Prediction{attr, obj};
  };
  return {topk_of(closed), topk_of(closed_orig)};
}

Evaluator::Prediction Evaluator::score_fast_model(const torch::Tensor& logits,
                                                  double bias, int64_t topk) {
  const int64_t B = logits.size(0);
  auto lg = logits.clone();
  auto seen = seen_mask_.to(lg.device()).unsqueeze(0).expand({B, -1});
  lg = lg + (~seen).to(lg.dtype()) * bias;
  auto close = close_mask_.to(lg.device()).unsqueeze(0).expand({B, -1});
  lg = lg.masked_fill(~close, -1e10);
  auto topk_res = lg.topk(topk, -1);
  auto idx = std::get<1>(topk_res).contiguous().view({-1});
  auto all_id = all_id_pair_.to(lg.device());
  auto attr = all_id.index_select(0, idx).select(1, 0).view({-1, topk});
  auto obj = all_id.index_select(0, idx).select(1, 1).view({-1, topk});
  return Prediction{attr, obj};
}

namespace {

/// 计算 (seen_match, unseen_match) 向量（与 Python _process 一致，在 CPU 上）。
struct MatchResult {
  std::vector<double> seen_match;
  std::vector<double> unseen_match;
  double seen_mean = 0.0;
  double unseen_mean = 0.0;
};

MatchResult process_predictions(const Evaluator::Prediction& pred,
                                const std::vector<int64_t>& a_label,
                                const std::vector<int64_t>& o_label,
                                const std::vector<int64_t>& c_label,
                                const std::vector<bool>& is_seen,
                                int64_t topk) {
  // 用 torch 在 CPU 上向量化计算
  auto a_lab = torch::tensor(a_label);
  auto o_lab = torch::tensor(o_label);
  auto pred_a = pred.attr.cpu();
  auto pred_o = pred.obj.cpu();
  auto attr_match = (a_lab.unsqueeze(1).expand({-1, topk}) == pred_a);
  auto obj_match = (o_lab.unsqueeze(1).expand({-1, topk}) == pred_o);
  auto match = (attr_match & obj_match).any(1).to(torch::kFloat32);
  std::vector<int64_t> seen_flags_list(is_seen.size());
  for (size_t k = 0; k < is_seen.size(); ++k) seen_flags_list[k] = is_seen[k] ? 1 : 0;
  auto seen_mask = torch::tensor(seen_flags_list, torch::dtype(torch::kLong));
  MatchResult out;
  auto c_idx = torch::tensor(c_label, torch::dtype(torch::kLong));
  auto seen_flags = seen_mask.index_select(0, c_idx).to(torch::kBool);
  auto seen_sel = torch::nonzero(seen_flags).reshape({-1});
  auto unseen_sel = torch::nonzero(~seen_flags).reshape({-1});
  double seen_mean = 0.0, unseen_mean = 0.0;
  if (seen_sel.numel() > 0) {
    seen_mean = match.index_select(0, seen_sel).mean().item<double>();
  }
  if (unseen_sel.numel() > 0) {
    unseen_mean = match.index_select(0, unseen_sel).mean().item<double>();
  }
  out.seen_mean = seen_mean;
  out.unseen_mean = unseen_mean;
  return out;
}

}  // namespace

EvalStats Evaluator::compute(const torch::Tensor& logits,
                             const torch::Tensor& a_label,
                             const torch::Tensor& o_label,
                             const torch::Tensor& c_label,
                             const torch::Tensor& logits_a,
                             const torch::Tensor& logits_o,
                             const torch::Tensor& logits_c_head,
                             const c10::optional<torch::Tensor>& logits_c_cls) {
  // 全部转换到 CPU float32 进行计算（评估阶段对速度不敏感，确保数值一致）
  auto lg = logits.detach().cpu().to(torch::kFloat32);
  auto a_lab_v = a_label.cpu();
  auto o_lab_v = o_label.cpu();
  auto c_lab_v = c_label.cpu();

  // 1) unbiased predictions（用大 bias=1e3 加上 seen 调整并限制 close 掩码，
  //    与 Python score_model(logits, bias=1e3) 的 "unbiased" 分支一致）
  auto [biased, unbiased] = generate_predictions(lg.clone(), 1e3f, 1);

  auto a_match = (a_lab_v == unbiased.attr.squeeze(-1)).to(torch::kFloat32);
  auto o_match = (o_lab_v == unbiased.obj.squeeze(-1)).to(torch::kFloat32);
  double a_acc = a_match.mean().item<double>();
  double o_acc = o_match.mean().item<double>();

  // seen / unseen 划分（根据 c_label 对应的 pair 是否在 train_pair 中）
  auto is_seen_vec = is_seen_;

  std::vector<int64_t> a_l, o_l, c_l;
  {
    auto a_c = a_lab_v.contiguous();
    a_l.assign(a_c.data_ptr<int64_t>(), a_c.data_ptr<int64_t>() + a_c.numel());
    auto o_c = o_lab_v.contiguous();
    o_l.assign(o_c.data_ptr<int64_t>(), o_c.data_ptr<int64_t>() + o_c.numel());
    auto c_c = c_lab_v.contiguous();
    c_l.assign(c_c.data_ptr<int64_t>(), c_c.data_ptr<int64_t>() + c_c.numel());
  }
  auto biased_match = process_predictions(biased, a_l, o_l, c_l, is_seen_vec, 1);

  // 2) AUC / HM：对 unseen 样本 sweep bias
  //   Python: correct_scores = scores[arange(B), c_label][unseen_ind]
  //   max_seen_scores = scores[unseen_ind][:, seen_mask].topk(topk)[0][:, topk-1]
  auto seen_idx_list = torch::nonzero(seen_mask_.to(lg.device())).reshape({-1});
  auto unseen_sel_idx = torch::nonzero(~torch::tensor(
      [&]() {
        std::vector<int64_t> flags;
        for (int64_t c : c_l) flags.push_back(is_seen_vec[c] ? 1 : 0);
        return flags;
      }(), torch::dtype(torch::kBool))).reshape({-1});
  // correct_scores for unseen
  auto correct_scores = lg.gather(1, c_lab_v.unsqueeze(1)).squeeze(1).index_select(0, unseen_sel_idx);
  auto lg_unseen = lg.index_select(0, unseen_sel_idx);
  auto seen_scores = lg_unseen.index_select(1, seen_idx_list);
  int64_t top1 = std::min<int64_t>(1, seen_scores.size(1));
  auto max_seen_score = std::get<0>(seen_scores.topk(top1, -1)).select(1, top1 - 1);
  auto unseen_score_diff = max_seen_score - correct_scores;

  // 筛选出 biased 预测命中的 unseen 样本（match on unbiased? Python 用 biased_unseen_match）
  // Python: unseen_matches = stats["biased_unseen_match"].bool()
  // 这里按 process_predictions 中 unseen 的 mask 复现
  std::vector<int64_t> unseen_indices;
  for (size_t i = 0; i < c_l.size(); ++i) {
    if (!is_seen_vec[c_l[i]]) unseen_indices.push_back(static_cast<int64_t>(i));
  }
  // 计算 biased 下所有样本是否 match
  auto biased_pred_a = biased.attr.squeeze(-1);
  auto biased_pred_o = biased.obj.squeeze(-1);
  auto biased_attr_match = (a_lab_v == biased_pred_a);
  auto biased_obj_match = (o_lab_v == biased_pred_o);
  auto biased_match_all = (biased_attr_match & biased_obj_match);
  // unseen 部分的 match
  auto unseen_match_sel = biased_match_all.index_select(
      0, torch::tensor(unseen_indices));
  auto hit = torch::nonzero(unseen_match_sel).reshape({-1});
  auto diffs = unseen_score_diff.index_select(0, hit) - 1e-4;
  auto sorted_diffs = std::get<0>(diffs.sort());
  const int64_t magic_binsize = 20;
  int64_t n_diff = sorted_diffs.size(0);
  int64_t bias_skip = std::max<int64_t>(n_diff / magic_binsize, 1);
  std::vector<double> bias_list;
  auto diffs_cpu = sorted_diffs.contiguous();
  const float* dp = diffs_cpu.data_ptr<float>();
  for (int64_t i = 0; i < n_diff; i += bias_skip) bias_list.push_back(dp[i]);

  double seen_match_max = biased_match.seen_mean;
  double unseen_match_max = biased_match.unseen_mean;
  std::vector<double> seen_acc, unseen_acc;
  for (double bias : bias_list) {
    auto pred = score_fast_model(lg.clone(), bias, 1);
    auto mr = process_predictions(pred, a_l, o_l, c_l, is_seen_vec, 1);
    seen_acc.push_back(mr.seen_mean);
    unseen_acc.push_back(mr.unseen_mean);
  }
  seen_acc.push_back(seen_match_max);
  unseen_acc.push_back(unseen_match_max);

  // 梯形积分 AUC
  double area = 0.0;
  for (size_t i = 1; i < seen_acc.size(); ++i) {
    area += (seen_acc[i] + seen_acc[i - 1]) * 0.5 * (unseen_acc[i] - unseen_acc[i - 1]);
  }
  double max_seen_val = *std::max_element(seen_acc.begin(), seen_acc.end());
  double max_unseen_val = *std::max_element(unseen_acc.begin(), unseen_acc.end());
  double max_hm = 0.0;
  for (size_t i = 0; i < seen_acc.size(); ++i) {
    double s = seen_acc[i], u = unseen_acc[i];
    double hm = (s > 0 && u > 0) ? 2 * s * u / (s + u) : 0.0;
    max_hm = std::max(max_hm, hm);
  }

  EvalStats stats;
  stats.metrics["Unseen"] = max_unseen_val;
  stats.metrics["Seen"] = max_seen_val;
  stats.metrics["HM"] = max_hm;
  stats.metrics["AUC"] = area;
  stats.metrics["a_acc"] = a_acc;
  stats.metrics["o_acc"] = o_acc;
  for (const auto& k : kEvalMetricKeys) {
    if (stats.metrics.find(k) == stats.metrics.end()) {
      stats.metrics[k] = std::numeric_limits<double>::quiet_NaN();
    }
  }
  if (logits_a.defined()) {
    auto la = logits_a.detach().cpu();
    stats.metrics["a_head_acc"] =
        (la.argmax(-1) == a_lab_v).to(torch::kFloat32).mean().item<double>();
  }
  if (logits_o.defined()) {
    auto lo = logits_o.detach().cpu();
    stats.metrics["o_head_acc"] =
        (lo.argmax(-1) == o_lab_v).to(torch::kFloat32).mean().item<double>();
  }
  if (logits_c_head.defined()) {
    auto lc = logits_c_head.detach().cpu();
    stats.metrics["c_head_acc"] =
        (lc.argmax(-1) == c_lab_v).to(torch::kFloat32).mean().item<double>();
  }
  if (logits_c_cls.has_value() && logits_c_cls->defined()) {
    auto lc = logits_c_cls->detach().cpu();
    stats.metrics["cls_head_acc"] =
        (lc.argmax(-1) == c_lab_v).to(torch::kFloat32).mean().item<double>();
  }
  return stats;
}

}  // namespace quaddec
