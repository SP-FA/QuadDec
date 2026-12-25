// =============================================================================
//  评估器（对应 Python utils/evaluator.py）
//
//  实现 CZSL 指标：AUC / Seen / Unseen / HM 以及各 head 准确率。
//  融合逻辑与 Python SetEvaluator.final_logits 一致：
//      logits_c = c_w * logits_c_head + (a_post * o_post) + cls_w * logits_pair
//  其中 a_post = pred_a[ids_a] * a_infer_weight（w_a 为 0 时退化为 1）。
// =============================================================================
#pragma once

#include "quaddec/data/dataset.h"
#include "quaddec/models/model.h"
#include "quaddec/utils/config.h"

#include <torch/torch.h>
#include <map>
#include <string>
#include <vector>

namespace quaddec {

/// 评估指标的固定顺序（与 Python EVAL_METRIC_KEYS 一致）。
extern const std::vector<std::string> kEvalMetricKeys;

struct EvalStats {
  std::map<std::string, double> metrics;

  double at(const std::string& k) const {
    auto it = metrics.find(k);
    return it == metrics.end() ? std::numeric_limits<double>::quiet_NaN() : it->second;
  }
};

/// 融合后 logits 容器。
struct FinalLogits {
  torch::Tensor pair;      // [B, K_c] 融合后的 pair logits（主指标）
  torch::Tensor attr;      // [B, K_a]
  torch::Tensor obj;       // [B, K_o]
  torch::Tensor comp_head; // [B, K_c] 仅 comp head
  torch::Tensor pair_cls;  // [B, K_c] CLS→text pair（可未定义）
};

/// 在全部样本上的汇总数据（用于一次评估计算）。
struct EvalCollector {
  std::vector<torch::Tensor> logits;
  std::vector<torch::Tensor> logits_a;
  std::vector<torch::Tensor> logits_o;
  std::vector<torch::Tensor> logits_c_head;
  std::vector<torch::Tensor> logits_pair;
  std::vector<torch::Tensor> bias_mb;
  std::vector<torch::Tensor> valid_mb;
  torch::Tensor a_label;
  torch::Tensor o_label;
  torch::Tensor c_label;
  torch::Tensor bias_mb_all;
  torch::Tensor valid_mb_all;
  bool has_pair_cls = false;
  bool has_mb = false;
  double mb_bias_max = 0.0;
};

class Evaluator {
 public:
  Evaluator(const Vocab& vocab, const torch::Tensor& seen_mask,
            const torch::Tensor& close_mask, const Config& cfg,
            torch::Device device);

  void set_vocab_embeddings(const torch::Tensor& t_a, const torch::Tensor& t_o,
                            const torch::Tensor& t_c);
  const torch::Tensor& vocab_t_a() const { return vocab_t_a_; }
  const torch::Tensor& vocab_t_o() const { return vocab_t_o_; }
  const torch::Tensor& vocab_t_c() const { return vocab_t_c_; }

  /// 融合得到 logits（对应 Python final_logits）。
  FinalLogits final_logits(const ModelOutput& res);

  /// 计算全部指标：输入为汇总后的 [N, K] 张量与标签 [N]。
  EvalStats compute(const torch::Tensor& logits, const torch::Tensor& a_label,
                    const torch::Tensor& o_label, const torch::Tensor& c_label,
                    const torch::Tensor& logits_a, const torch::Tensor& logits_o,
                    const torch::Tensor& logits_c_head,
                    const c10::optional<torch::Tensor>& logits_c_cls);

  const torch::Tensor& seen_mask() const { return seen_mask_; }
  const torch::Tensor& close_mask() const { return close_mask_; }
  const torch::Tensor& all_id_pair() const { return all_id_pair_; }
  const Vocab& vocab() const { return vocab_; }

  struct Prediction {
    torch::Tensor attr, obj;  // [B, topk]
  };

 private:
  std::pair<Prediction, Prediction> generate_predictions(
      torch::Tensor logits, float bias, int64_t topk);
  Prediction score_fast_model(const torch::Tensor& logits, double bias,
                              int64_t topk);

  torch::Tensor all_id_pair_;
  torch::Tensor seen_mask_;
  torch::Tensor close_mask_;
  torch::Tensor vocab_t_a_, vocab_t_o_, vocab_t_c_;
  torch::Tensor seen_indices_;
  std::vector<bool> is_seen_;
  Vocab vocab_;
  Config cfg_;
  torch::Device device_;
  double temperature_ = 0.07;
};

}  // namespace quaddec
