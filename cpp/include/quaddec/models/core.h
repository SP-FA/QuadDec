// =============================================================================
//  CORE 模型（Conditional Object-guided Residual Evidence）
//
//  对象 query 通过交叉注意力从 CLIP 多尺度 patch 中检索物体证据；其注意力
//  分数经末层阈值规则选出属性 patch；属性 query 只读取被选中的 patch。
//
//  与 Python model/main_models/CORE.py 保持参数命名、计算路径与数值语义一致：
//    o_query / a_query           [1,1,dim] 可学习查询
//    o_attn / a_attn             MultiHeadAttention
//    a_head / o_head             PredictHead
//    c_head                      [Linear(dim*2, dim*mult), SafeBN, ReLU, Drop, Linear]
//    backbone                    CLIP2（model/clip.py）
// =============================================================================
#pragma once

#include "quaddec/models/model.h"
#include "quaddec/ops/clip.h"
#include "quaddec/ops/modules.h"

namespace quaddec {

class CORE : public ModelBase {
 public:
  explicit CORE(const Config& cfg);

  ModelOutput forward(const Batch& batch, int64_t epoch,
                      bool return_mb_data, bool stage1) override;

  std::string model_name() const override { return "core"; }
  void bind_vocab(const Vocab& vocab, const SimpleTokenizer& tokenizer) override;
  void freeze_for_stage1() override;
  void restore_stage2_trainable() override;
  CLIP2& backbone() override { return *backbone_; }

  /// 记忆库描述子（导出给 memory bank）：解耦投影 + 逐图逐层中心化。
  std::pair<torch::Tensor, torch::Tensor> memory_bank_descriptors(
      const torch::Tensor& img_feat);

  CLIP2* backbone_ptr() const { return backbone_.get(); }
  int64_t dim() const { return dim_; }
  int64_t n_layers() const { return n_layers_; }
  int64_t num_patches_per_layer() const { return n_per_layer_; }

  const std::string& decouple_mode() const { return mb_decouple_mode_; }
  bool image_center() const { return mb_image_center_; }

 private:
  torch::Tensor branch_value(const MultiHeadAttention& attn,
                             const torch::Tensor& patches);
  torch::Tensor branch_evidence(const MultiHeadAttention& attn,
                                const torch::Tensor& patches);
  std::pair<torch::Tensor, torch::Tensor> decouple_patches(
      const torch::Tensor& patches);
  torch::Tensor center_per_layer(const torch::Tensor& desc);
  torch::Tensor build_output(const torch::Tensor& evidence,
                             const torch::Tensor& o_feat);
  void per_layer_score_stats(const torch::Tensor& scores,
                             const torch::Tensor& mask,
                             ModelOutput& out);

  int64_t dim_ = 768;
  int64_t n_heads_ = 12;
  double dropout_ = 0.1;
  std::vector<int64_t> layer_indices_;
  int64_t n_layers_ = 0;
  int64_t n_per_layer_ = 0;

  std::unique_ptr<CLIP2> backbone_;
  torch::Tensor o_query_, a_query_;
  std::unique_ptr<MultiHeadAttention> o_attn_, a_attn_;

  // PredictHead 参数（a_head / o_head）
  torch::Tensor a_lin1_w_, a_lin1_b_, a_lin2_w_, a_lin2_b_;
  torch::Tensor a_bn_w_, a_bn_b_, a_bn_rm_, a_bn_rv_;
  torch::Tensor o_lin1_w_, o_lin1_b_, o_lin2_w_, o_lin2_b_;
  torch::Tensor o_bn_w_, o_bn_b_, o_bn_rm_, o_bn_rv_;
  // c_head 参数
  torch::Tensor c_lin0_w_, c_lin0_b_, c_bn_w_, c_bn_b_, c_bn_rm_, c_bn_rv_;
  torch::Tensor c_lin4_w_, c_lin4_b_;

  // 阈值选择参数
  double threshold_score_ = 0.65;
  int64_t threshold_k_min_ = 5;
  double threshold_k_max_ratio_ = 0.25;
  double threshold_degenerate_eps_ = 1e-3;

  // 记忆库描述子配置
  std::string mb_decouple_mode_ = "evidence";
  bool mb_image_center_ = true;

  // c_head 配置
  double c_head_dropout_ = 0.2;
  double head_dropout_ = 0.2;
};

}  // namespace quaddec
