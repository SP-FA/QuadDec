// =============================================================================
//  CLIP2 主干（视觉 + 文本 + 可训练微调参数）
//
//  参数命名与 Python model/clip.py 的 CLIP2 完全一致（前缀 backbone）：
//    backbone.clip.visual.*            CLIP 视觉 Transformer 原始权重
//    backbone.clip.transformers...     文本 Transformer 原始权重
//    backbone.lrpm_modules.{i}.*       LRPM 低秩调制器（method="lrpm"）
//    backbone.init_p_a / init_p_o      初始 prompt token（method="lrpm"）
//    backbone.prompt_tuner.*           PromptTuner（method="prompt"）
//    backbone.additional_visual_params.*  Adapter（method="adapter"）
//    backbone.lora_modules.*           LoRA（method="lora"）
//
//  性能优化：
//    * 视觉/文本内部激活统一 NLD 布局，避免逐层 permute + contiguous 拷贝
//    * 自注意力使用 fused SDPA kernel
//    * 词表文本编码使用前缀 KV 共享：同一模板的前缀 token 只计算一次，
//      后缀（属性/对象/组合词）批量前向，token 量减少 ~2.6 倍
//    * 活跃的参数通过 ParamModule 树管理，按名字匹配加载 Python checkpoint
// =============================================================================
#pragma once

#include "quaddec/core/param_tree.h"
#include "quaddec/utils/tokenizer.h"

#include <torch/torch.h>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

namespace quaddec {

/// 与 Python CLIP 的 LayerNorm 一致：fp32 计算后转回原 dtype。
torch::Tensor clip_layer_norm(const torch::Tensor& x, const torch::Tensor& w,
                              const torch::Tensor& b, double eps = 1e-5);

/// CLIP 原始权重（只读，float32，保存在指定设备）。
struct CLIPRawWeights {
  struct Block {
    torch::Tensor ln1_w, ln1_b, in_proj_w, in_proj_b;
    torch::Tensor out_proj_w, out_proj_b;
    torch::Tensor ln2_w, ln2_b, c_fc_w, c_fc_b, c_proj_w, c_proj_b;
  };
  torch::Tensor visual_class_embedding;
  torch::Tensor visual_positional_embedding;
  torch::Tensor visual_conv1_weight;
  torch::Tensor visual_ln_pre_w, visual_ln_pre_b;
  torch::Tensor visual_ln_post_w, visual_ln_post_b;
  torch::Tensor visual_proj;
  std::vector<Block> visual_blocks;
  int64_t num_visual_layers = 0;
  int64_t visual_width = 0;
  int64_t image_resolution = 224;
  int64_t patch_size = 14;

  torch::Tensor token_embedding;
  torch::Tensor positional_embedding;
  torch::Tensor ln_final_w, ln_final_b;
  torch::Tensor text_projection;
  torch::Tensor logit_scale;
  std::vector<Block> text_blocks;
  int64_t num_text_layers = 0;
  int64_t text_width = 0;

  /// 从 CLIP 权重文件（TorchScript 归档 .pt）读取。
  static CLIPRawWeights load(const std::string& path, torch::Device device,
                             int64_t context_length = 8);
};

/// LRPM（Low-Rank Primitive Modulator）。输入输出 NLD [B, N, C]。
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

/// CLIP2：视觉 + 文本主干。
class CLIP2 : public ParamModule {
 public:
  struct Options {
    std::string clip_arch = "ViT-L/14";
    std::string clip_weight_path;  // 若空则使用 ~/.cache/clip/ViT-L-14.pt
    std::vector<int64_t> layer_indices = {-1};
    std::string visual_finetune_method = "none";
    std::string text_finetune_method = "none";
    int64_t finetune_layers = 0;
    int64_t adapter_dim = 64;
    double adapter_dropout = 0.1;
    double adapter_scalar = 0.1;
    int64_t lora_rank = 8;
    double lora_alpha = 16.0;
    int64_t vocab_text_chunk_size = 1024;
    bool use_prompt_amp = false;
    std::string prompt_amp_dtype = "float16";
    double attr_dropout = 0.0;
    int64_t context_length = 8;
  };

  CLIP2(const Options& opts, const std::string& prefix, torch::Device device);

  // ---- 视觉路径 -------------------------------------------------------------
  struct VisualOutput {
    torch::Tensor img_cls;            // [B, dim]
    torch::Tensor patch_feats;        // [B, L_sel * N_patches, dim]
    torch::Tensor p_a, p_o;           // [B,1,dim] 或未定义
    bool has_prompts = false;
  };
  /// Args: image [B,3,224,224]（fp32 输入，与视觉权重精度一致）
  VisualOutput encode_image(const torch::Tensor& image,
                            bool return_prompts = false);

  // ---- 文本路径 -------------------------------------------------------------
  /// 绑定文本词表（构造 prompt_tuner / soft_a_o 等）。
  void set_text_vocab(const std::vector<std::string>& t_a,
                      const std::vector<std::string>& t_o,
                      const torch::Tensor& all_id_pair,
                      const torch::Tensor& train_id_pair,
                      const SimpleTokenizer& tokenizer);

  struct VocabText {
    torch::Tensor t_a, t_o, t_c;  // [K, dim]，已 L2 归一化
  };
  /// 编码词表文本特征：
  ///   pair_idx: [K_p, 2]，指定 t_c 行序
  ///   training_mode: 训练模式（启用 attr_dropout）
  ///   with_grad: 是否保留计算图
  VocabText encode_vocab_text_features(const torch::Tensor& pair_idx,
                                       bool training_mode, bool with_grad);

  /// 返回当前 epoch 的词表文本特征（prompt 模式下训练期每步重算，
  /// 评估期按 epoch 缓存；非 prompt 模式返回 false 表示应使用静态 buffer）。
  bool get_vocab_text_features(int64_t epoch_id, bool training, VocabText& out);

  /// 单独编码 token 序列（供测试与 embedding 构造）：
  ///   ids [B, ctx] long；token_tensors 可选 [B, ctx, d_t]
  /// Returns: [B, out_dim]（EOS 处 text_projection 输出，未归一化）
  torch::Tensor encode_tokens(const torch::Tensor& ids,
                              const c10::optional<torch::Tensor>& token_tensors,
                              bool enable_pos_emb);
  /// 同上，返回 L2 归一化后的特征（对应 Python encode_text）。
  torch::Tensor encode_text_tokens(const torch::Tensor& ids,
                                   const c10::optional<torch::Tensor>& token_tensors);

  /// 供 PromptTuner 初始化使用（内部调用）。
  std::map<std::string, torch::Tensor> prompt_tuner_params() const;

  int64_t dim() const { return embed_dim_; }
  int64_t num_visual_layers() const { return num_visual_layers_; }
  int64_t num_text_layers() const { return num_text_layers_; }
  bool has_prompt_tuner() const { return tuner_initialized_; }
  const std::string& text_finetune_method() const { return text_method_; }
  /// 运行时切换文本微调方式（Stage 1 关闭 prompt 重编码 → "none"，
  /// Stage 2 恢复）；切换时使评估期词表特征缓存失效。
  void set_text_finetune_method(const std::string& method) {
    text_method_ = method;
    has_eval_cache_ = false;
    eval_cache_epoch_ = -1;
  }
  /// 使评估期 prompt 词表特征缓存失效（参数更新后调用）。
  void invalidate_eval_vocab_cache() {
    has_eval_cache_ = false;
    eval_cache_epoch_ = -1;
  }
  const std::string& visual_finetune_method() const { return visual_method_; }
  const std::vector<int64_t>& layer_indices() const { return layer_indices_; }
  const std::vector<int64_t>& resolved_layer_indices() const { return resolved_layers_; }
  const CLIPRawWeights& raw() const { return raw_; }
  int64_t num_patches_per_layer() const { return grid_ * grid_; }
  int64_t image_resolution() const { return image_resolution_; }
  int64_t patch_size() const { return patch_size_; }

  /// 冻结/设置可训练参数：按微调方法决定 requires_grad（Python 语义）。
  void apply_finetune_freeze();

  /// 训练/评估模式（只影响 dropout；CLIP 主干始终保持 eval 行为）。
  /// 必须递归到子模块（LRPM / adapter / prompt_tuner），否则 eval 时
  /// LRPM dropout 仍然开启，评估结果会随机波动。
  void train(bool on = true) override { ParamModule::train(on); }

 private:
  struct VisualParams {
    torch::Tensor class_embedding, positional_embedding, conv1_w;
    torch::Tensor ln_pre_w, ln_pre_b, ln_post_w, ln_post_b, proj;
    std::vector<CLIPRawWeights::Block> blocks;
  };
  struct TextParams {
    torch::Tensor token_embedding, positional_embedding;
    torch::Tensor ln_final_w, ln_final_b, text_projection;
    std::vector<CLIPRawWeights::Block> blocks;
  };

  torch::Tensor visual_block_forward(int64_t i, torch::Tensor x,
                                     torch::Tensor& p_a, torch::Tensor& p_o);
  torch::Tensor lora_attention(int64_t i, torch::Tensor x);
  torch::Tensor adapter_mlp_attention(int64_t i, torch::Tensor x, int64_t slot);

  /// 文本前向的通用内部实现：支持带前缀 KV 缓存的后缀前向。
  /// prefix_x: [1, P, C] 已含 positional embedding 的前缀输入（P 可为 0）
  /// suffix_x: [B, S, C] 后缀输入
  /// 注意：prefix 与 suffix 共享同一组权重；prefix 逐层计算得到 KV 缓存，
  /// suffix 每层对前缀 KV + 自身做因果注意力。
  torch::Tensor text_forward_with_prefix(const torch::Tensor& prefix_x,
                                          const torch::Tensor& suffix_x,
                                          int64_t eos_index_in_suffix);

  /// 构造 (prefix_x, suffix_x) 的输入嵌入。
  void build_prompt_inputs(const torch::Tensor& pair_idx,
                           const SimpleTokenizer& tok,
                           torch::Tensor& comp_prefix, torch::Tensor& comp_suffix,
                           torch::Tensor& attr_prefix, torch::Tensor& attr_suffix,
                           torch::Tensor& obj_prefix, torch::Tensor& obj_suffix,
                           int64_t& comp_eos, int64_t& attr_eos, int64_t& obj_eos);

  void init_prompt_tuner(const SimpleTokenizer& tok);
  void load_tokenizer(const std::string& bpe_path);

  CLIPRawWeights raw_;
  std::string prefix_;
  std::string visual_method_;
  std::string text_method_;
  std::vector<int64_t> layer_indices_;
  std::vector<int64_t> resolved_layers_;
  int64_t num_visual_layers_ = 0;
  int64_t num_text_layers_ = 0;
  int64_t visual_width_ = 0;
  int64_t text_width_ = 0;
  int64_t embed_dim_ = 768;
  int64_t grid_ = 16;
  int64_t image_resolution_ = 224;
  int64_t patch_size_ = 14;
  int64_t context_length_ = 8;

  int64_t finetune_layers_ = 0;
  int64_t adapter_dim_ = 64;
  double adapter_dropout_ = 0.1;
  double adapter_scalar_ = 0.1;
  int64_t lora_rank_ = 8;
  double lora_alpha_ = 16.0;
  int64_t chunk_size_ = 1024;
  bool use_prompt_amp_ = false;
  torch::ScalarType prompt_amp_dtype_ = torch::kFloat16;
  double attr_dropout_ = 0.0;

  VisualParams vp_;
  TextParams tp_;

  // 可训练微调参数
  std::vector<std::unique_ptr<LRPM>> lrpm_;
  torch::Tensor init_p_a_, init_p_o_;
  std::vector<torch::Tensor> adapter_down_w_, adapter_down_b_, adapter_up_w_, adapter_up_b_;
  std::vector<torch::Tensor> lora_a_w_, lora_b_w_;

  // prompt tuner 参数
  torch::Tensor soft_a_o_, a_ctx_, o_ctx_, c_ctx_;
  bool tuner_initialized_ = false;
  bool has_vocab_ = false;
  std::vector<std::string> t_a_, t_o_;
  torch::Tensor all_id_pair_, train_id_pair_;
  int64_t offset_ = 0;
  torch::Tensor soft_a_o_fixed_;

  // 模板 token id（由 tokenizer 计算）
  torch::Tensor comp_ids_, attr_ids_, obj_ids_;  // [ctx] long
  torch::Tensor causal_mask_;  // [ctx, ctx] additive

  // 评估期 prompt 缓存
  VocabText eval_cache_;
  int64_t eval_cache_epoch_ = -1;
  bool has_eval_cache_ = false;

  std::unique_ptr<SimpleTokenizer> tokenizer_;
  std::string attr_type_bpe_path_;
};

}  // namespace quaddec
