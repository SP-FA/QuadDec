// =============================================================================
//  CLIP 视觉/文本主干（ParamModule 参数树）
//
//  参数命名与 Python 版 state_dict 完全一致（点分完整路径），从而可直接
//  加载 Python 训练的 checkpoint。支持：
//    * 视觉微调：none / partial / adapter / lora / lrpm
//    * 文本微调：none / prompt（PromptTuner）
//    * 多尺度层特征提取（layer_indices）
//    * 文本词表编码：前缀共享（causal prefix cache）优化
//
//  布局约定：全部内部激活采用 NLD（[B, N, C]），避免逐层 permute + contiguous
//  的显存拷贝；与 nn.MultiheadAttention 默认的 LND 布局不同但数学等价。
// =============================================================================
#pragma once

#include "quaddec/core/param_tree.h"
#include "quaddec/utils/tokenizer.h"

#include <torch/torch.h>
#include <map>
#include <string>
#include <vector>

namespace quaddec {

/// 与 Python CLIP 的 LayerNorm 一致：fp32 计算后转回原 dtype。
torch::Tensor clip_layer_norm(const torch::Tensor& x, const torch::Tensor& w,
                              const torch::Tensor& b, double eps = 1e-5);
/// QuickGELU: x * sigmoid(1.702 * x)
torch::Tensor quick_gelu(const torch::Tensor& x);

/// CLIP 原始权重（只读），由 ViT-L-14.pt / ViT-B-32.pt 加载。
struct CLIPRawWeights {
  torch::Tensor visual_class_embedding;       // [C]
  torch::Tensor visual_positional_embedding;  // [N+1, C]
  torch::Tensor visual_conv1_weight;          // [C, 3, P, P]
  torch::Tensor visual_ln_pre_w, visual_ln_pre_b;
  torch::Tensor visual_ln_post_w, visual_ln_post_b;
  torch::Tensor visual_proj;                  // [C, out_dim]
  struct Block {
    torch::Tensor ln1_w, ln1_b, in_proj_w, in_proj_b;
    torch::Tensor out_proj_w, out_proj_b;
    torch::Tensor ln2_w, ln2_b, c_fc_w, c_fc_b, c_proj_w, c_proj_b;
  };
  std::vector<Block> visual_blocks;
  int64_t num_visual_layers = 0;
  int64_t visual_width = 0;
  int64_t image_resolution = 224;
  int64_t patch_size = 14;

  torch::Tensor token_embedding;       // [V, d_t]
  torch::Tensor positional_embedding;  // [ctx, d_t]
  torch::Tensor ln_final_w, ln_final_b;
  torch::Tensor text_projection;       // [d_t, out_dim]
  std::vector<Block> text_blocks;
  int64_t num_text_layers = 0;
  int64_t text_width = 0;
  int64_t vocab_size = 0;

  /// 从 CLIP 权重文件（TorchScript 归档）读取到指定设备（float32）。
  static CLIPRawWeights load(const std::string& path, torch::Device device,
                             int64_t context_length = 8);
};

/// LRPM（Low-Rank Primitive Modulator）。
/// 输入输出为 NLD（[B, N, C]）。
class LRPM : public ParamModule {
 public:
  LRPM(int64_t d_model, int64_t bottleneck, double dropout,
       double adapter_scalar, const std::string& prefix);

  /// x: [B, N, C] -> (delta_x [B,N,C], f_a [B,1,C], f_o [B,1,C])
  std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> forward(
      torch::Tensor x);

  torch::Tensor down_w, down_b, up_a_w, up_a_b, up_o_w, up_o_b;
  torch::Tensor norm_a_w, norm_a_b, norm_o_w, norm_o_b;
  torch::Tensor attn_a_w, attn_a_b, attn_o_w, attn_o_b;
  double dropout_p = 0.0;
  double adapter_scalar = 0.1;
};

/// 视觉主干模块。
class VisualBackbone : public ParamModule {
 public:
  struct Options {
    std::vector<int64_t> layer_indices;
    std::string method = "none";  // none|partial|adapter|lora|lrpm
    int64_t finetune_layers = 0;
    int64_t adapter_dim = 64;
    double adapter_dropout = 0.1;
    double adapter_scalar = 0.1;
    int64_t lora_rank = 8;
    double lora_alpha = 16.0;
  };

  VisualBackbone(const CLIPRawWeights& raw, const Options& opts,
                 const std::string& prefix, torch::Device device);

  struct Output {
    torch::Tensor img_cls;      // [B, out_dim]
    torch::Tensor patch_feats;  // [B, L_sel * N_patches, out_dim]
    torch::Tensor p_a;          // [B, 1, out_dim] 或未定义（非 lrpm）
    torch::Tensor p_o;
    bool has_prompts = false;
  };
  Output encode_image(torch::Tensor image, bool return_prompts = false);

  /// 设置训练模式（冻结的主干始终保持 eval；只影响 dropout）。
  void train(bool on = true) { training_ = on; }

  int64_t num_layers() const { return num_visual_layers_; }
  int64_t embed_dim() const { return visual_width_; }
  int64_t image_resolution() const { return image_resolution_; }
  int64_t patch_size() const { return patch_size_; }
  const std::string& method() const { return method_; }
  const std::vector<int64_t>& resolved_layers() const { return resolved_layers_; }

 private:
  torch::Tensor block_forward(int64_t i, torch::Tensor x, torch::Tensor& p_a,
                              torch::Tensor& p_o);
  torch::Tensor lora_attention(int64_t i, torch::Tensor x);

  // 视觉参数（Python 命名去掉前缀后）
  torch::Tensor class_embedding_, positional_embedding_;
  torch::Tensor ln_pre_w_, ln_pre_b_, ln_post_w_, ln_post_b_, proj_;
  torch::Tensor conv1_w_;
  struct BlockParams {
    torch::Tensor ln1_w, ln1_b, in_proj_w, in_proj_b, out_proj_w, out_proj_b;
    torch::Tensor ln2_w, ln2_b, c_fc_w, c_fc_b, c_proj_w, c_proj_b;
  };
  std::vector<BlockParams> blocks_;

  // LRPM / adapter / lora 参数
  std::vector<std::shared_ptr<LRPM>> lrpm_;
  torch::Tensor init_p_a_, init_p_o_;
  std::vector<torch::Tensor> adapter_down_w_, adapter_down_b_;
  std::vector<torch::Tensor> adapter_up_w_, adapter_up_b_;
  std::vector<torch::Tensor> lora_a_w_, lora_b_w_;  // 每层 4 个: q,k,v,out

  int64_t num_visual_layers_ = 0;
  int64_t visual_width_ = 0;
  int64_t image_resolution_ = 224;
  int64_t patch_size_ = 14;
  std::vector<int64_t> layer_indices_;
  std::vector<int64_t> resolved_layers_;
  std::string method_;
  int64_t finetune_layers_ = 0;
  int64_t adapter_dim_ = 64;
  double adapter_dropout_ = 0.1;
  double adapter_scalar_ = 0.1;
  int64_t lora_rank_ = 8;
  double lora_alpha_ = 16.0;
};

/// 文本主干（含 PromptTuner）。
class TextBackbone : public ParamModule {
 public:
  struct Options {
    std::string method = "none";  // none | prompt
    int64_t vocab_text_chunk_size = 1024;
    bool use_prompt_amp = false;
    std::string prompt_amp_dtype = "float16";
    double attr_dropout = 0.0;
  };

  TextBackbone(const CLIPRawWeights& raw, const Options& opts,
               const std::string& prefix, torch::Device device);

  /// 绑定词表（t_a / t_o 文本、all/train pair 索引）并初始化 prompt 参数。
  void set_text_vocab(const std::vector<std::string>& t_a,
                      const std::vector<std::string>& t_o,
                      const torch::Tensor& all_id_pair,
                      const torch::Tensor& train_id_pair,
                      const SimpleTokenizer& tokenizer);

  struct VocabText {
    torch::Tensor t_a, t_o, t_c;
  };
  /// 编码词表文本特征：
  ///   pair_idx: [K_p, 2] 指定 t_c 行的 (attr,obj) 索引顺序。
  ///   training_mode: 是否训练模式（决定 attr_dropout 与 grad）。
  ///   with_grad: 是否保留梯度。
  VocabText encode_vocab_text_features(const torch::Tensor& pair_idx,
                                       bool training_mode, bool with_grad);

  /// 编码单条 token 序列（内部辅助，公开供测试）：
  ///   ids: [B, ctx] long
  ///   token_tensors: 可选 [B, ctx, d_t] 嵌入
  /// Returns: [B, out_dim]（EOS 位置的 text_projection 输出，未归一化）
  torch::Tensor encode_tokens(const torch::Tensor& ids,
                              const c10::optional<torch::Tensor>& token_tensors,
                              bool enable_pos_emb,
                              c10::optional<torch::ScalarType> dtype);

  const std::string& method() const { return method_; }
  bool has_prompt_tuner() const { return tuner_initialized_; }
  PromptTuner* prompt_tuner() { return prompt_tuner_.get(); }
  int64_t num_text_layers() const { return num_text_layers_; }
  int64_t text_width() const { return text_width_; }

  /// 初始化 prompt tuner 参数（由 set_text_vocab 调用，也可单独测试）。
  void init_prompt_tuner(const SimpleTokenizer& tokenizer);

  /// PromptTuner 参数（Python: backbone.prompt_tuner.{soft_a_o,a_ctx,o_ctx,c_ctx}）
  std::unique_ptr<ParamModule> prompt_tuner_;
  torch::Tensor soft_a_o_, a_ctx_, o_ctx_, c_ctx_;

 private:
  torch::Tensor encode_suffix_with_prefix(
      const torch::Tensor& prefix_tokens,
      const torch::Tensor& suffix_tokens,
      torch::Tensor& out_kv_cache);
  torch::Tensor text_block_forward(int64_t l, torch::Tensor x,
                                   const c10::optional<torch::Tensor>& k_prefix,
                                   const c10::optional<torch::Tensor>& v_prefix,
                                   bool return_kv, torch::Tensor* k_out,
                                   torch::Tensor* v_out);
  torch::Tensor build_soft_a_o_fixed(const SimpleTokenizer& tok) const;

  // 文本主干参数
  torch::Tensor token_embedding_, positional_embedding_;
  torch::Tensor ln_final_w_, ln_final_b_, text_projection_;
  std::vector<BlockParams> text_blocks_;

  std::string method_;
  int64_t chunk_size_ = 1024;
  bool use_prompt_amp_ = false;
  torch::ScalarType prompt_amp_dtype_ = torch::kFloat16;
  double attr_dropout_ = 0.0;
  bool tuner_initialized_ = false;
  bool has_vocab_ = false;

  std::vector<std::string> t_a_, t_o_;
  torch::Tensor all_id_pair_, train_id_pair_;
  int64_t offset_ = 0;
  torch::Tensor ctx_ids_comp_, ctx_ids_attr_, ctx_ids_obj_;  // [ctx] long
  // 固定（非 prompt 模式）的 soft_a_o
  torch::Tensor soft_a_o_fixed_;
  // prompt 模式下 prompt_tuner 的参数已通过 ParamModule 注册
};

}  // namespace quaddec
