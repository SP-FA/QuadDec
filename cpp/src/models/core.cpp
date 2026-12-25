// =============================================================================
//  CORE 模型实现
// =============================================================================
#include "quaddec/models/core.h"

#include "quaddec/ops/cuda_kernels.h"
#include "quaddec/ops/memory_bank.h"
#include "quaddec/utils/torch_io.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace quaddec {

namespace {

std::string clip_arch_of(const Config& cfg) {
  return cfg.get_string("clip_arch", "ViT-L/14");
}

int64_t dim_of_clip_arch(const std::string& arch) {
  return arch == "ViT-B/32" ? 512 : 768;
}

}  // namespace

CORE::CORE(const Config& cfg) {
  const std::string arch = clip_arch_of(cfg);
  dim_ = cfg.get_int("dim", dim_of_clip_arch(arch));
  n_heads_ = cfg.get_int("n_heads", 12);
  dropout_ = cfg.get_double("dropout", 0.1);
  layer_indices_ = cfg.get_int_list("layer_indices", {-1});
  n_layers_ = static_cast<int64_t>(layer_indices_.size());
  threshold_score_ = cfg.get_double("threshold_score", 0.5);
  threshold_k_min_ = cfg.get_int("threshold_k_min", 5);
  threshold_k_max_ratio_ = cfg.get_double("threshold_k_max_ratio", 0.5);
  threshold_degenerate_eps_ = cfg.get_double("threshold_degenerate_eps", 1e-3);
  mb_decouple_mode_ = cfg.get_string("memory_bank_decouple_mode", "evidence");
  if (mb_decouple_mode_ != "none" && mb_decouple_mode_ != "value" &&
      mb_decouple_mode_ != "evidence") {
    throw std::runtime_error("memory_bank_decouple_mode 必须为 none|value|evidence");
  }
  mb_image_center_ = cfg.get_bool("memory_bank_image_center", true);
  c_head_dropout_ = cfg.get_double("c_head_dropout", 0.2);
  head_dropout_ = cfg.get_double("head_dropout", 0.2);

  CLIP2::Options bopts;
  bopts.clip_arch = arch;
  bopts.clip_weight_path = cfg.get_string("clip_weight_path", "");
  bopts.layer_indices = layer_indices_;
  bopts.visual_finetune_method = cfg.get_string("visual_finetune_method", "none");
  bopts.text_finetune_method = cfg.get_string("text_finetune_method", "none");
  bopts.finetune_layers = cfg.get_int("finetune_layers", 0);
  bopts.adapter_dim = cfg.get_int("adapter_dim", 64);
  bopts.adapter_dropout = cfg.get_double("adapter_dropout", 0.1);
  bopts.adapter_scalar = cfg.get_double("adapter_scalar", 0.1);
  bopts.lora_rank = cfg.get_int("lora_rank", 8);
  bopts.lora_alpha = cfg.get_double("lora_alpha", 16.0);
  bopts.vocab_text_chunk_size = cfg.get_int("vocab_text_chunk_size", 1024);
  bopts.use_prompt_amp = cfg.get_bool("use_prompt_amp", false);
  bopts.prompt_amp_dtype = cfg.get_string("prompt_amp_dtype", "float16");
  bopts.attr_dropout = cfg.get_double("attr_dropout", 0.0);
  bopts.context_length = 8;
  backbone_ = std::make_unique<CLIP2>(bopts, "backbone", torch::kCPU);
  add_submodule(*backbone_, "");
  n_per_layer_ = backbone_->num_patches_per_layer();
  // 校验 layer_indices（负数解析 + 去重）在 CLIP2 中完成，同步 n_layers_
  n_layers_ = static_cast<int64_t>(backbone_->resolved_layer_indices().size());

  // 可学习 query 参数
  auto opts = torch::TensorOptions().dtype(torch::kFloat32);
  o_query_ = register_param("o_query", torch::randn({1, 1, dim_}, opts) * 0.02);
  a_query_ = register_param("a_query", torch::randn({1, 1, dim_}, opts) * 0.02);

  // 注意力模块（Python 命名：o_attn / a_attn）
  o_attn_ = std::make_unique<MultiHeadAttention>(dim_, n_heads_, dropout_, "o_attn");
  a_attn_ = std::make_unique<MultiHeadAttention>(dim_, n_heads_, dropout_, "a_attn");
  add_submodule(*o_attn_, "");
  add_submodule(*a_attn_, "");
  int64_t hidden_mult = cfg.get_int("head_hidden_mult", 2);
  // 构建 a_head / o_head 参数（命名与 Python 一致，prefix = "a_head" / "o_head"）
  auto build_head = [&](const std::string& prefix,
                        torch::Tensor& l1w, torch::Tensor& l1b,
                        torch::Tensor& l2w, torch::Tensor& l2b,
                        torch::Tensor& bw, torch::Tensor& bb,
                        torch::Tensor& brm, torch::Tensor& brv) {
    int64_t hidden = dim_ * hidden_mult;
    auto init_w = [&](int64_t o, int64_t i) {
      auto w = torch::empty({o, i}, opts);
      torch::nn::init::kaiming_uniform_(w, std::sqrt(5.0));
      float bound = 1.0f / std::sqrt(static_cast<float>(i));
      return w.uniform_(-bound, bound);
    };
    auto init_b = [&](int64_t o) {
      float bound = 1.0f / std::sqrt(static_cast<float>(o));
      return torch::empty({o}, opts).uniform_(-bound, bound);
    };
    std::string p = prefix + ".";
    l1w = register_param(p + "linear1.weight", init_w(hidden, dim_));
    l1b = register_param(p + "linear1.bias", init_b(hidden));
    l2w = register_param(p + "linear2.weight", init_w(dim_, hidden));
    l2b = register_param(p + "linear2.bias", init_b(dim_));
    bw = register_param(p + "norm.weight", torch::ones({hidden}, opts));
    bb = register_param(p + "norm.bias", torch::zeros({hidden}, opts));
    brm = register_buffer(p + "norm.running_mean", torch::zeros({hidden}, opts));
    brv = register_buffer(p + "norm.running_var", torch::ones({hidden}, opts));
    register_buffer(p + "norm.num_batches_tracked",
                    torch::zeros({}, torch::TensorOptions().dtype(torch::kLong)));
  };
  build_head("a_head", a_lin1_w_, a_lin1_b_, a_lin2_w_, a_lin2_b_,
             a_bn_w_, a_bn_b_, a_bn_rm_, a_bn_rv_);
  build_head("o_head", o_lin1_w_, o_lin1_b_, o_lin2_w_, o_lin2_b_,
             o_bn_w_, o_bn_b_, o_bn_rm_, o_bn_rv_);

  // c_head: Linear(dim*2, c_hidden), SafeBatchNorm1d(c_hidden), ReLU, Dropout,
  //         Linear(c_hidden, dim)
  int64_t c_hidden = dim_ * cfg.get_int("c_head_hidden_mult", 4);
  auto init_w = [&](int64_t o, int64_t i) {
    auto w = torch::empty({o, i}, opts);
    torch::nn::init::kaiming_uniform_(w, std::sqrt(5.0));
    float bound = 1.0f / std::sqrt(static_cast<float>(i));
    return w.uniform_(-bound, bound);
  };
  auto init_b = [&](int64_t o) {
    float bound = 1.0f / std::sqrt(static_cast<float>(o));
    return torch::empty({o}, opts).uniform_(-bound, bound);
  };
  c_lin0_w_ = register_param("c_head.0.weight", init_w(c_hidden, dim_ * 2));
  c_lin0_b_ = register_param("c_head.0.bias", init_b(c_hidden));
  c_bn_w_ = register_param("c_head.1.weight", torch::ones({c_hidden}, opts));
  c_bn_b_ = register_param("c_head.1.bias", torch::zeros({c_hidden}, opts));
  c_bn_rm_ = register_buffer("c_head.1.running_mean", torch::zeros({c_hidden}, opts));
  c_bn_rv_ = register_buffer("c_head.1.running_var", torch::ones({c_hidden}, opts));
  register_buffer("c_head.1.num_batches_tracked",
                  torch::zeros({}, torch::TensorOptions().dtype(torch::kLong)));
  c_lin4_w_ = register_param("c_head.4.weight", init_w(dim_, c_hidden));
  c_lin4_b_ = register_param("c_head.4.bias", init_b(dim_));
}

void CORE::bind_vocab(const Vocab& vocab, const SimpleTokenizer& tokenizer) {
  backbone_->set_text_vocab(vocab.attr.id2str, vocab.obj.id2str,
                            vocab.all_id_pair, vocab.train_id_pair, tokenizer);
  // CLIP2 在绑定词表时可能注册新的 prompt_tuner 参数，刷新参数表
  resync_from_children();
}

void CORE::freeze_for_stage1() {
  // Stage 1：仅训练 o_attn / o_head / o_query / LRPM 参数
  for (auto& kv : params_) {
    if (!kv.second.is_leaf()) continue;
    const std::string& n = kv.first;
    bool trainable = (n.rfind("o_attn.", 0) == 0) ||
                     (n.rfind("o_head.", 0) == 0) ||
                     (n.rfind("o_query", 0) == 0) ||
                     (n.find("backbone.lrpm_modules.") != std::string::npos) ||
                     (n.rfind("backbone.init_p_a", 0) == 0) ||
                     (n.rfind("backbone.init_p_o", 0) == 0);
    kv.second.set_requires_grad(trainable);
  }
}

void CORE::restore_stage2_trainable() {
  // Stage 2：恢复所有可训练参数（先按 CLIP2 微调规则设定主干，再打开 CORE 层）
  backbone_->apply_finetune_freeze();
  for (auto& kv : params_) {
    if (!kv.second.is_leaf()) continue;
    // 非 backbone.* 前缀的参数（o_query / a_query / o_attn / a_attn / heads）
    // 默认可训练
    if (kv.first.rfind("backbone.", 0) != 0) {
      kv.second.set_requires_grad(true);
    }
  }
}

torch::Tensor CORE::branch_value(const MultiHeadAttention& attn,
                                 const torch::Tensor& patches) {
  // 对应 Python attn.V(patches)
  return torch::nn::functional::linear(patches, attn.V_w, attn.V_b);
}

torch::Tensor CORE::branch_evidence(const MultiHeadAttention& attn,
                                    const torch::Tensor& patches) {
  auto v = branch_value(attn, patches);
  return torch::nn::functional::linear(v, attn.lin_w, attn.lin_b);
}

std::pair<torch::Tensor, torch::Tensor> CORE::decouple_patches(
    const torch::Tensor& patches) {
  if (mb_decouple_mode_ == "none") return {patches, patches};
  if (mb_decouple_mode_ == "value") {
    return {branch_value(*a_attn_, patches), branch_value(*o_attn_, patches)};
  }
  return {branch_evidence(*a_attn_, patches), branch_evidence(*o_attn_, patches)};
}

torch::Tensor CORE::center_per_layer(const torch::Tensor& desc) {
  const int64_t B = desc.size(0);
  const int64_t T = desc.size(1);
  const int64_t D = desc.size(2);
  auto x = desc.reshape({B, n_layers_, T / n_layers_, D}).to(torch::kFloat32);
  x = x - x.mean(2, /*keepdim=*/true);
  return x.reshape({B, T, D}).contiguous();
}

std::pair<torch::Tensor, torch::Tensor> CORE::memory_bank_descriptors(
    const torch::Tensor& img_feat) {
  torch::NoGradGuard ng;
  auto x = img_feat.to(torch::kFloat32);
  auto [attr_desc, obj_desc] = decouple_patches(x);
  attr_desc = attr_desc.to(torch::kFloat32);
  obj_desc = obj_desc.to(torch::kFloat32);
  if (mb_image_center_) {
    attr_desc = center_per_layer(attr_desc);
    obj_desc = center_per_layer(obj_desc);
  }
  return {attr_desc, obj_desc};
}

torch::Tensor CORE::build_output(const torch::Tensor& evidence,
                                 const torch::Tensor& o_feat) {
  // a_head(evidence) / o_head(o_feat)
  auto run_head = [&](const torch::Tensor& x, const torch::Tensor& l1w,
                      const torch::Tensor& l1b, const torch::Tensor& l2w,
                      const torch::Tensor& l2b, const torch::Tensor& bw,
                      const torch::Tensor& bb, const torch::Tensor& brm,
                      const torch::Tensor& brv) {
    auto h = torch::nn::functional::linear(x, l1w, l1b);
    h = safe_batch_norm_1d(h, brm, brv, bw, bb, training_, 0.1, 1e-5);
    h = torch::relu(h);
    h = torch::dropout(h, head_dropout_, training_);
    return torch::nn::functional::linear(h, l2w, l2b);
  };
  auto a = run_head(evidence, a_lin1_w_, a_lin1_b_, a_lin2_w_, a_lin2_b_,
                    a_bn_w_, a_bn_b_, a_bn_rm_, a_bn_rv_);
  auto o = run_head(o_feat, o_lin1_w_, o_lin1_b_, o_lin2_w_, o_lin2_b_,
                    o_bn_w_, o_bn_b_, o_bn_rm_, o_bn_rv_);
  auto c_feat = torch::cat({a, o}, -1);
  auto norm = c_feat.norm(2, -1, /*keepdim=*/true).clamp_min(1e-6);
  c_feat = c_feat / norm;
  auto h = torch::nn::functional::linear(c_feat, c_lin0_w_, c_lin0_b_);
  h = safe_batch_norm_1d(h, c_bn_rm_, c_bn_rv_, c_bn_w_, c_bn_b_, training_,
                         0.1, 1e-5);
  h = torch::relu(h);
  h = torch::dropout(h, c_head_dropout_, training_);
  auto epsilon = torch::nn::functional::linear(h, c_lin4_w_, c_lin4_b_);
  return torch::stack({a, o, epsilon}, 1);
}

void CORE::per_layer_score_stats(const torch::Tensor& scores,
                                 const torch::Tensor& mask, ModelOutput& out) {
  const int64_t n_per = n_per_layer_;
  auto scores_l = scores.detach().view({-1, n_layers_, n_per});
  auto layer_mean = scores_l.mean(-1);           // [B, L]
  auto layer_std = scores_l.std(-1, /*unbiased=*/true);
  auto layer_k = mask.to(torch::kFloat32).view({-1, n_layers_, n_per}).sum(-1);
  auto layer_k_frac = layer_k / static_cast<double>(n_per);
  auto layer_score_mass = scores_l.sum(-1);      // [B, L]
  auto layer_focus = torch::softmax(layer_score_mass, -1).mean(0);  // [L]
  out.layer_mean.clear();
  out.layer_k_frac.clear();
  out.layer_focus.clear();
  for (int64_t l = 0; l < n_layers_; ++l) {
    out.layer_mean.push_back(layer_mean.select(1, l).mean().item<double>());
    (void)layer_std;
    out.layer_k_frac.push_back(layer_k_frac.select(1, l).mean().item<double>());
    out.layer_focus.push_back(layer_focus.select(0, l).item<double>());
  }
  (void)n_per_layer_;
}

ModelOutput CORE::forward(const Batch& batch, int64_t epoch,
                          bool return_mb_data, bool stage1) {
  const auto device = o_query_.device();
  auto image = batch.image.to(device);

  // 视觉主干
  auto vis = backbone_->encode_image(image, /*return_prompts=*/true);
  auto img_cls = vis.img_cls;
  auto img_feat = vis.patch_feats;  // [B, L*N, dim]
  const int64_t B = img_feat.size(0);
  const int64_t N = img_feat.size(1);
  const int64_t n_per = N / n_layers_;
  n_per_layer_ = n_per;

  // 查询向量：LRPM 时用实例感知 prompt 替换静态 query
  torch::Tensor o_query, a_query;
  if (vis.has_prompts) {
    o_query = vis.p_o;  // [B, 1, dim]
    a_query = vis.p_a;
  } else {
    o_query = o_query_.expand({B, -1, -1});
    a_query = a_query_.expand({B, -1, -1});
  }

  // 1) 对象注意力
  auto [o_out, attn_o] = o_attn_->forward(o_query, img_feat, img_feat);
  auto o_feat = o_out.squeeze(1);

  // 2) 末层阈值 patch 选择（attn_o 平均 heads 得到 logits）
  auto scores = attn_o.mean(1).squeeze(1);  // [B, N]
  torch::Tensor mask, k_sel, degenerate;
  if (scores.is_cuda()) {
    cuda_ops::last_layer_threshold_mask(mask, k_sel, degenerate, scores, n_per,
                                        threshold_score_, threshold_k_min_,
                                        threshold_k_max_ratio_,
                                        threshold_degenerate_eps_);
  } else {
    // CPU 回退（与 kernel 同算法）
    auto last = scores.narrow(1, N - n_per, n_per);
    auto smin = std::get<0>(last.min(-1));
    auto smax = std::get<0>(last.max(-1));
    auto rng = smax - smin;
    auto scale = last.abs().mean(-1);
    auto degen = rng < (threshold_degenerate_eps_ * (scale + 1e-6));
    int64_t k_max = std::min<int64_t>(
        n_per, std::max<int64_t>(1, static_cast<int64_t>(std::ceil(n_per * threshold_k_max_ratio_))));
    auto s_norm = (last - smin.unsqueeze(-1)) / rng.clamp_min(1e-9).unsqueeze(-1);
    auto count = (s_norm > threshold_score_).sum(-1);
    k_sel = count.clamp(threshold_k_min_, k_max);
    k_sel = torch::where(degen, torch::full_like(k_sel, k_max), k_sel);
    auto sorted = last.sort(-1, /*descending=*/true);
    auto order = std::get<1>(sorted);
    auto ranks = torch::arange(n_per, torch::TensorOptions().dtype(torch::kLong));
    auto picked = ranks.view({1, n_per}) < k_sel.unsqueeze(-1);
    auto mask49 = torch::zeros({B, n_per}, torch::TensorOptions().dtype(torch::kBool));
    mask49.scatter_(1, order, picked);
    mask = mask49.repeat({1, n_layers_});
    degenerate = degen;
  }

  // 3) 属性注意力（只读取被选中的 patch）
  auto key_mask = mask.unsqueeze(1);  // [B,1,N]
  auto [a_out, attn_a] = a_attn_->forward(a_query, img_feat, img_feat, key_mask);
  auto evidence = a_out.squeeze(1);

  ModelOutput out;
  out.output_v = build_output(evidence, o_feat);
  out.img_cls = img_cls;
  out.patch_masks = mask.unsqueeze(1);  // [B,1,N]
  out.selector_scores = scores;
  out.attn_a = attn_a;

  // 诊断统计：只保留设备张量，不做 .item()（避免每步多次 CUDA 同步，
  // 由调用方在需要打印时调用 extract_diag() 一次性同步）。
  {
    auto k_f = k_sel.to(torch::kFloat32);
    out.diag_k = torch::stack({
        k_f.mean(),
        k_f.min(),
        k_f.max(),
        degenerate.to(torch::kFloat32).mean(),
    });
    if (n_layers_ > 1) {
      const int64_t n_per = n_per_layer_;
      auto scores_l = scores.detach().view({-1, n_layers_, n_per});
      auto layer_mean = scores_l.mean(-1);  // [B, L]
      auto layer_k = mask.to(torch::kFloat32).view({-1, n_layers_, n_per}).sum(-1) /
                     static_cast<double>(n_per);
      auto layer_focus = torch::softmax(scores_l.sum(-1), -1).mean(0);  // [L]
      out.diag_layer = torch::stack({
          layer_mean.mean(0),
          layer_k.mean(0),
          layer_focus,
      });  // [3, L]
    }
    out.has_diag = true;
  }

  // Stage 1：辅助物体预测（自我一致性）
  if (stage1) {
    auto [aux_o, aux_attn] = o_attn_->forward(o_query.detach(), img_feat,
                                              img_feat, key_mask);
    (void)aux_attn;
    auto h = torch::nn::functional::linear(aux_o.squeeze(1), o_lin1_w_, o_lin1_b_);
    h = safe_batch_norm_1d(h, o_bn_rm_, o_bn_rv_, o_bn_w_, o_bn_b_, training_,
                           0.1, 1e-5);
    h = torch::relu(h);
    h = torch::dropout(h, head_dropout_, training_);
    out.aux_o = torch::nn::functional::linear(h, o_lin2_w_, o_lin2_b_);
  }

  // 记忆库导出
  if (return_mb_data) {
    torch::NoGradGuard ng;
    auto attr_scores = attn_a.mean(1).squeeze(1);  // [B,N]
    auto obj_scores = scores;
    const int64_t D = img_feat.size(2);
    auto [attr_desc, obj_desc] = memory_bank_descriptors(img_feat);
    out.per_layer_attr_scores = attr_scores.view({B, n_layers_, n_per});
    out.per_layer_obj_scores = obj_scores.view({B, n_layers_, n_per});
    out.per_layer_patches = img_feat.view({B, n_layers_, n_per, D});
    out.per_layer_attr_patches = attr_desc.view({B, n_layers_, n_per, D});
    out.per_layer_obj_patches = obj_desc.view({B, n_layers_, n_per, D});
  }

  // prompt 词表文本特征
  CLIP2::VocabText vt;
  if (backbone_->get_vocab_text_features(epoch, training_, vt)) {
    out.vocab_t_a = vt.t_a;
    out.vocab_t_o = vt.t_o;
    out.vocab_t_c = vt.t_c;
    out.has_vocab_text = true;
  }
  return out;
}

}  // namespace quaddec
