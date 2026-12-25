// =============================================================================
//  CSPQ 模型（Conditional Sparse Primitive Queries）
//
//  与 Python model/main_models/CSPQ.py 保持参数命名与计算路径一致：
//    o_query / type_queries                                  可学习查询
//    cross_attn_o / cross_attn_a                             MultiHeadAttention
//    selector                                                SparsePatchSelector
//    router                                                  Sequential(Linear(2C,C), GELU, Linear(C,num_types))
//    a_head / o_head                                         PredictHead
//    c_head                                                  Sequential(Linear(2C,C*mult), LayerNorm, GELU, Linear)
//    backbone                                                CLIP2
// =============================================================================
#pragma once

#include "quaddec/models/model.h"
#include "quaddec/ops/attention.h"
#include "quaddec/ops/clip.h"
#include "quaddec/ops/modules.h"
#include "quaddec/ops/sparse_patch.h"

namespace quaddec {

class CSPQ : public ModelBase {
 public:
  explicit CSPQ(const Config& cfg);

  ModelOutput forward(const Batch& batch, int64_t epoch,
                      bool return_mb_data, bool stage1) override;

  std::string model_name() const override { return "cspq"; }
  void bind_vocab(const Vocab& vocab, const SimpleTokenizer& tokenizer) override;
  void freeze_for_stage1() override {}
  CLIP2& backbone() override { return *backbone_; }

 private:
  int64_t dim_ = 768;
  int64_t n_heads_ = 12;
  double dropout_ = 0.1;
  int64_t num_types_ = 6;
  int64_t queries_per_type_ = 2;

  std::unique_ptr<CLIP2> backbone_;
  torch::Tensor o_query_;
  torch::Tensor type_queries_;
  std::unique_ptr<MultiHeadAttention> cross_attn_o_, cross_attn_a_;
  // SparsePatchSelector 参数
  torch::Tensor sel_q_w_, sel_q_b_, sel_k_w_, sel_k_b_;
  double sel_ratio_ = 0.1;
  double sel_tau_ = 1.0;
  // router 参数
  torch::Tensor router0_w_, router0_b_, router2_w_, router2_b_;
  // heads
  torch::Tensor a_lin1_w_, a_lin1_b_, a_lin2_w_, a_lin2_b_;
  torch::Tensor a_bn_w_, a_bn_b_, a_bn_rm_, a_bn_rv_;
  torch::Tensor o_lin1_w_, o_lin1_b_, o_lin2_w_, o_lin2_b_;
  torch::Tensor o_bn_w_, o_bn_b_, o_bn_rm_, o_bn_rv_;
  // c_head: Linear(dim*2, c_hidden), LayerNorm(c_hidden), GELU, Linear(c_hidden, dim)
  torch::Tensor c_lin0_w_, c_lin0_b_, c_ln1_w_, c_ln1_b_;
  torch::Tensor c_lin3_w_, c_lin3_b_;
  double head_dropout_ = 0.2;
};

}  // namespace quaddec
