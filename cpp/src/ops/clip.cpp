// =============================================================================
//  CLIP2 主干实现（视觉 / 文本 / LRPM / PromptTuner）
// =============================================================================
#include "quaddec/ops/clip.h"

#include <torch/script.h>
#include <ATen/autocast_mode.h>

#include <cmath>
#include <filesystem>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace quaddec {

namespace {

/// Prompt 词表文本编码专用的 autocast 作用域（对应 Python
/// CLIP2._prompt_autocast：只降低文本塔前向的精度/显存，不影响视觉与损失）。
struct PromptAmpScope {
  bool enabled = false;
  bool prev_enabled = false;
  torch::ScalarType prev_dtype = torch::kFloat16;

  PromptAmpScope(bool on, torch::ScalarType dtype) {
    if (!on) return;
    if (!at::autocast::is_enabled() || at::autocast::get_autocast_gpu_dtype() != dtype) {
      prev_enabled = at::autocast::is_enabled();
      prev_dtype = at::autocast::get_autocast_gpu_dtype();
      at::autocast::set_autocast_gpu_dtype(dtype);
      at::autocast::set_enabled(on);
    }
    at::autocast::increment_nesting();
    enabled = true;
  }
  ~PromptAmpScope() {
    if (!enabled) return;
    at::autocast::decrement_nesting();
    if (prev_enabled != at::autocast::is_enabled() || prev_dtype != torch::kFloat16) {
      // 恢复进入前的状态（仅在确实改动过时）
      at::autocast::set_autocast_gpu_dtype(prev_dtype);
      at::autocast::set_enabled(prev_enabled);
    }
  }
};

torch::Tensor linear_op(const torch::Tensor& x, const torch::Tensor& w,
                        const torch::Tensor& b) {
  return torch::nn::functional::linear(x, w, b);
}

/// scaled_dot_product_attention 的薄封装（LibTorch 2.1 的 ATen 层提供）。
torch::Tensor sdpa(const torch::Tensor& q, const torch::Tensor& k,
                   const torch::Tensor& v,
                   const c10::optional<torch::Tensor>& mask) {
  if (mask.has_value()) {
    // mask 的 dtype 必须与 q 一致：autocast 下 q 可能已被降为 fp16，
    // 而 mask 仍为 fp32，若不转换会回退到 math 实现且显著变慢。
    auto m = (*mask).scalar_type() == q.scalar_type() ? *mask
                                                       : mask->to(q.scalar_type());
    return at::scaled_dot_product_attention(q, k, v, m, 0.0, false,
                                            c10::nullopt);
  }
  return at::scaled_dot_product_attention(q, k, v, c10::nullopt, 0.0, false,
                                          c10::nullopt);
}

torch::Tensor clip_mlp_nld(const torch::Tensor& x, const torch::Tensor& ln2_w,
                           const torch::Tensor& ln2_b, const torch::Tensor& cf_w,
                           const torch::Tensor& cf_b, const torch::Tensor& cp_w,
                           const torch::Tensor& cp_b) {
  auto h = clip_layer_norm(x, ln2_w, ln2_b);
  h = linear_op(h, cf_w, cf_b);
  h = h * torch::sigmoid(1.702 * h);  // QuickGELU
  return linear_op(h, cp_w, cp_b);
}

torch::Tensor find_param(std::map<std::string, torch::Tensor>& table,
                         const std::string& name) {
  auto it = table.find(name);
  if (it == table.end()) {
    throw std::runtime_error("CLIP 权重缺少参数 '" + name + "'");
  }
  return it->second;
}

torch::Tensor make_block_params(std::map<std::string, torch::Tensor>& table,
                                const std::string& pfx,
                                bool register_into,
                                std::vector<std::pair<std::string, torch::Tensor>>* out) {
  CLIPRawWeights::Block b;
  b.ln1_w = find_param(table, pfx + "ln_1.weight");
  b.ln1_b = find_param(table, pfx + "ln_1.bias");
  b.in_proj_w = find_param(table, pfx + "attn.in_proj_weight");
  b.in_proj_b = find_param(table, pfx + "attn.in_proj_bias");
  b.out_proj_w = find_param(table, pfx + "attn.out_proj.weight");
  b.out_proj_b = find_param(table, pfx + "attn.out_proj.bias");
  b.ln2_w = find_param(table, pfx + "ln_2.weight");
  b.ln2_b = find_param(table, pfx + "ln_2.bias");
  b.c_fc_w = find_param(table, pfx + "mlp.c_fc.weight");
  b.c_fc_b = find_param(table, pfx + "mlp.c_fc.bias");
  b.c_proj_w = find_param(table, pfx + "mlp.c_proj.weight");
  b.c_proj_b = find_param(table, pfx + "mlp.c_proj.bias");
  (void)register_into; (void)out;
  return b.ln1_w;  // 占位；真实用法见 CLIPRawWeights::load
}

}  // namespace

// -----------------------------------------------------------------------------
//  clip_layer_norm
// -----------------------------------------------------------------------------
torch::Tensor clip_layer_norm(const torch::Tensor& x, const torch::Tensor& w,
                              const torch::Tensor& b, double eps) {
  auto orig = x.scalar_type();
  auto xf = x.to(torch::kFloat32);
  auto y = torch::layer_norm(xf, {xf.size(-1)}, w.to(torch::kFloat32),
                             b.to(torch::kFloat32), eps);
  return y.to(orig);
}

// -----------------------------------------------------------------------------
//  CLIPRawWeights::load
// -----------------------------------------------------------------------------
CLIPRawWeights CLIPRawWeights::load(const std::string& path,
                                    torch::Device device,
                                    int64_t context_length) {
  auto module = torch::jit::load(path, torch::kCPU);
  std::map<std::string, torch::Tensor> table;
  for (auto p : module.named_parameters()) {
    table[p.name] = p.value.detach().to(torch::kFloat32).to(device).contiguous();
  }
  CLIPRawWeights w;
  w.visual_class_embedding = find_param(table, "visual.class_embedding");
  w.visual_positional_embedding = find_param(table, "visual.positional_embedding");
  w.visual_conv1_weight = find_param(table, "visual.conv1.weight");
  w.visual_ln_pre_w = find_param(table, "visual.ln_pre.weight");
  w.visual_ln_pre_b = find_param(table, "visual.ln_pre.bias");
  w.visual_ln_post_w = find_param(table, "visual.ln_post.weight");
  w.visual_ln_post_b = find_param(table, "visual.ln_post.bias");
  w.visual_proj = find_param(table, "visual.proj");
  w.visual_width = w.visual_conv1_weight.size(0);
  w.patch_size = w.visual_conv1_weight.size(3);
  int64_t n_pos = w.visual_positional_embedding.size(0);
  int64_t grid = static_cast<int64_t>(std::llround(std::sqrt(static_cast<double>(n_pos - 1))));
  w.image_resolution = grid * w.patch_size;
  w.num_visual_layers = 0;
  for (int64_t i = 0;; ++i) {
    std::string pfx = "visual.transformer.resblocks." + std::to_string(i) + ".";
    if (table.find(pfx + "ln_1.weight") == table.end()) break;
    Block b;
    b.ln1_w = find_param(table, pfx + "ln_1.weight");
    b.ln1_b = find_param(table, pfx + "ln_1.bias");
    b.in_proj_w = find_param(table, pfx + "attn.in_proj_weight");
    b.in_proj_b = find_param(table, pfx + "attn.in_proj_bias");
    b.out_proj_w = find_param(table, pfx + "attn.out_proj.weight");
    b.out_proj_b = find_param(table, pfx + "attn.out_proj.bias");
    b.ln2_w = find_param(table, pfx + "ln_2.weight");
    b.ln2_b = find_param(table, pfx + "ln_2.bias");
    b.c_fc_w = find_param(table, pfx + "mlp.c_fc.weight");
    b.c_fc_b = find_param(table, pfx + "mlp.c_fc.bias");
    b.c_proj_w = find_param(table, pfx + "mlp.c_proj.weight");
    b.c_proj_b = find_param(table, pfx + "mlp.c_proj.bias");
    w.visual_blocks.push_back(std::move(b));
    ++w.num_visual_layers;
  }
  w.token_embedding = find_param(table, "token_embedding.weight");
  w.text_width = w.token_embedding.size(1);
  auto text_pos = find_param(table, "positional_embedding");
  if (context_length <= text_pos.size(0)) {
    w.positional_embedding = text_pos.narrow(0, 0, context_length).contiguous();
  } else {
    auto padded = torch::zeros({context_length, text_pos.size(1)}, text_pos.options());
    padded.narrow(0, 0, text_pos.size(0)).copy_(text_pos);
    w.positional_embedding = padded;
  }
  w.ln_final_w = find_param(table, "ln_final.weight");
  w.ln_final_b = find_param(table, "ln_final.bias");
  w.text_projection = find_param(table, "text_projection");
  {
    // logit_scale 在 CLIP 权重中为标量；Python 中 reshape 为 [1]
    auto ls = table.find("logit_scale");
    if (ls != table.end()) {
      w.logit_scale = ls->second.reshape({1});
    } else {
      w.logit_scale = torch::full({1}, std::log(1.0 / 0.07),
                                  torch::TensorOptions().dtype(torch::kFloat32));
    }
  }
  w.num_text_layers = 0;
  for (int64_t i = 0;; ++i) {
    std::string pfx = "transformer.resblocks." + std::to_string(i) + ".";
    if (table.find(pfx + "ln_1.weight") == table.end()) break;
    Block b;
    b.ln1_w = find_param(table, pfx + "ln_1.weight");
    b.ln1_b = find_param(table, pfx + "ln_1.bias");
    b.in_proj_w = find_param(table, pfx + "attn.in_proj_weight");
    b.in_proj_b = find_param(table, pfx + "attn.in_proj_bias");
    b.out_proj_w = find_param(table, pfx + "attn.out_proj.weight");
    b.out_proj_b = find_param(table, pfx + "attn.out_proj.bias");
    b.ln2_w = find_param(table, pfx + "ln_2.weight");
    b.ln2_b = find_param(table, pfx + "ln_2.bias");
    b.c_fc_w = find_param(table, pfx + "mlp.c_fc.weight");
    b.c_fc_b = find_param(table, pfx + "mlp.c_fc.bias");
    b.c_proj_w = find_param(table, pfx + "mlp.c_proj.weight");
    b.c_proj_b = find_param(table, pfx + "mlp.c_proj.bias");
    w.text_blocks.push_back(std::move(b));
    ++w.num_text_layers;
  }
  (void)make_block_params;
  return w;
}

// -----------------------------------------------------------------------------
//  LRPM
// -----------------------------------------------------------------------------
LRPM::LRPM(int64_t d_model, int64_t bottleneck, double dropout,
           double adapter_scalar_, const std::string& prefix)
    : dropout_p(dropout), adapter_scalar(adapter_scalar_) {
  auto opts = torch::TensorOptions().dtype(torch::kFloat32);
  const std::string p = prefix.empty() ? "" : (prefix + ".");
  down_w = register_param(p + "down_proj.weight",
                          torch::empty({bottleneck, d_model}, opts));
  down_b = register_param(p + "down_proj.bias",
                          torch::zeros({bottleneck}, opts));
  up_a_w = register_param(p + "up_proj_a.weight",
                          torch::empty({d_model, bottleneck}, opts));
  up_a_b = register_param(p + "up_proj_a.bias",
                          torch::zeros({d_model}, opts));
  up_o_w = register_param(p + "up_proj_o.weight",
                          torch::empty({d_model, bottleneck}, opts));
  up_o_b = register_param(p + "up_proj_o.bias",
                          torch::zeros({d_model}, opts));
  norm_a_w = register_param(p + "pool_norm_a.weight",
                            torch::ones({d_model}, opts));
  norm_a_b = register_param(p + "pool_norm_a.bias",
                            torch::zeros({d_model}, opts));
  norm_o_w = register_param(p + "pool_norm_o.weight",
                            torch::ones({d_model}, opts));
  norm_o_b = register_param(p + "pool_norm_o.bias",
                            torch::zeros({d_model}, opts));
  attn_a_w = register_param(p + "pool_attn_a.weight",
                            torch::zeros({1, d_model}, opts));
  attn_a_b = register_param(p + "pool_attn_a.bias",
                            torch::zeros({1}, opts));
  attn_o_w = register_param(p + "pool_attn_o.weight",
                            torch::zeros({1, d_model}, opts));
  attn_o_b = register_param(p + "pool_attn_o.bias",
                            torch::zeros({1}, opts));
  torch::NoGradGuard ng;
  torch::nn::init::kaiming_uniform_(down_w, std::sqrt(5.0));
  torch::nn::init::zeros_(up_a_w);
  torch::nn::init::zeros_(up_o_w);
  torch::nn::init::zeros_(down_b);
  torch::nn::init::zeros_(up_a_b);
  torch::nn::init::zeros_(up_o_b);
  torch::nn::init::zeros_(attn_a_w);
  torch::nn::init::zeros_(attn_a_b);
  torch::nn::init::zeros_(attn_o_w);
  torch::nn::init::zeros_(attn_o_b);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> LRPM::forward(
    torch::Tensor x) {
  auto down = linear_op(x, down_w, down_b);
  down = torch::dropout(down, dropout_p, training_);
  auto delta_a = linear_op(down, up_a_w, up_a_b);
  auto delta_o = linear_op(down, up_o_w, up_o_b);
  auto delta_x = 0.5 * (delta_a + delta_o) * adapter_scalar;

  auto na = torch::layer_norm(delta_a, {delta_a.size(-1)}, norm_a_w, norm_a_b, 1e-5);
  auto attn_a = linear_op(na, attn_a_w, attn_a_b);
  attn_a = torch::softmax(attn_a, 1);
  auto f_a = (delta_a * attn_a).sum(1, /*keepdim=*/true);

  auto no = torch::layer_norm(delta_o, {delta_o.size(-1)}, norm_o_w, norm_o_b, 1e-5);
  auto attn_o = linear_op(no, attn_o_w, attn_o_b);
  attn_o = torch::softmax(attn_o, 1);
  auto f_o = (delta_o * attn_o).sum(1, /*keepdim=*/true);
  return {delta_x, f_a, f_o};
}

// -----------------------------------------------------------------------------
//  CLIP2 构造与参数注册
// -----------------------------------------------------------------------------
CLIP2::CLIP2(const Options& opts, const std::string& prefix,
             torch::Device device)
    : prefix_(prefix) {
  std::string weight_path = opts.clip_weight_path;
  if (weight_path.empty()) {
    const char* home = std::getenv("HOME");
    std::string arch_file = opts.clip_arch == "ViT-B/32" ? "ViT-B-32.pt"
                          : opts.clip_arch == "ViT-B/16" ? "ViT-B-16.pt"
                                                        : "ViT-L-14.pt";
    weight_path = std::string(home ? home : ".") + "/.cache/clip/" + arch_file;
    if (!std::filesystem::exists(weight_path)) {
      // 兼容常见存放位置
      for (const char* cand : {"/mnt/SSD8T/.cache/models/clip/CLIP-ViT-L-14/pytorch_model.bin"}) {
        if (std::filesystem::exists(cand)) break;
      }
    }
  }
  raw_ = CLIPRawWeights::load(weight_path, device, opts.context_length);
  context_length_ = opts.context_length;
  visual_method_ = opts.visual_finetune_method;
  text_method_ = opts.text_finetune_method;
  layer_indices_ = opts.layer_indices;
  num_visual_layers_ = raw_.num_visual_layers;
  num_text_layers_ = raw_.num_text_layers;
  visual_width_ = raw_.visual_width;
  text_width_ = raw_.text_width;
  image_resolution_ = raw_.image_resolution;
  patch_size_ = raw_.patch_size;
  grid_ = image_resolution_ / patch_size_;
  embed_dim_ = raw_.visual_proj.size(1);
  finetune_layers_ = opts.finetune_layers;
  adapter_dim_ = opts.adapter_dim;
  adapter_dropout_ = opts.adapter_dropout;
  adapter_scalar_ = opts.adapter_scalar;
  lora_rank_ = opts.lora_rank;
  lora_alpha_ = opts.lora_alpha;
  chunk_size_ = opts.vocab_text_chunk_size;
  use_prompt_amp_ = opts.use_prompt_amp;
  prompt_amp_dtype_ = opts.prompt_amp_dtype == "bfloat16" ? torch::kBFloat16
                                                          : torch::kFloat16;
  attr_dropout_ = opts.attr_dropout;

  if (visual_method_ != "none" && visual_method_ != "partial" &&
      visual_method_ != "adapter" && visual_method_ != "lora" &&
      visual_method_ != "lrpm") {
    throw std::runtime_error("未知 visual_finetune_method: " + visual_method_);
  }
  if (text_method_ != "none" && text_method_ != "prompt") {
    throw std::runtime_error("未知 text_finetune_method: " + text_method_);
  }
  if (visual_method_ == "partial" && finetune_layers_ <= 0) {
    throw std::runtime_error("visual_finetune_method='partial' 需要 finetune_layers>=1");
  }
  // 解析 layer_indices
  resolved_layers_.clear();
  for (int64_t li : layer_indices_) {
    int64_t r = li < 0 ? li + num_visual_layers_ : li;
    if (r < 0 || r >= num_visual_layers_) {
      throw std::runtime_error("layer_indices 超范围: " + std::to_string(li));
    }
    resolved_layers_.push_back(r);
  }
  std::sort(resolved_layers_.begin(), resolved_layers_.end());
  if (std::adjacent_find(resolved_layers_.begin(), resolved_layers_.end()) !=
      resolved_layers_.end()) {
    throw std::runtime_error("layer_indices 解析后存在重复层");
  }
  if (resolved_layers_.empty()) resolved_layers_.push_back(num_visual_layers_ - 1);

  // ---------- 注册视觉参数（Python 命名：prefix.clip.visual.*）----------
  std::string vp = prefix + ".clip.visual";
  vp_.class_embedding = register_param(vp + ".class_embedding",
                                       raw_.visual_class_embedding.clone());
  vp_.positional_embedding = register_param(vp + ".positional_embedding",
                                            raw_.visual_positional_embedding.clone());
  vp_.conv1_w = register_param(vp + ".conv1.weight", raw_.visual_conv1_weight.clone());
  vp_.ln_pre_w = register_param(vp + ".ln_pre.weight", raw_.visual_ln_pre_w.clone());
  vp_.ln_pre_b = register_param(vp + ".ln_pre.bias", raw_.visual_ln_pre_b.clone());
  vp_.ln_post_w = register_param(vp + ".ln_post.weight", raw_.visual_ln_post_w.clone());
  vp_.ln_post_b = register_param(vp + ".ln_post.bias", raw_.visual_ln_post_b.clone());
  vp_.proj = register_param(vp + ".proj", raw_.visual_proj.clone());
  vp_.blocks.resize(num_visual_layers_);
  for (int64_t i = 0; i < num_visual_layers_; ++i) {
    std::string bp = vp + ".transformer.resblocks." + std::to_string(i) + ".";
    const auto& src = raw_.visual_blocks[i];
    auto& dst = vp_.blocks[i];
    dst.ln1_w = register_param(bp + "ln_1.weight", src.ln1_w.clone());
    dst.ln1_b = register_param(bp + "ln_1.bias", src.ln1_b.clone());
    dst.in_proj_w = register_param(bp + "attn.in_proj_weight", src.in_proj_w.clone());
    dst.in_proj_b = register_param(bp + "attn.in_proj_bias", src.in_proj_b.clone());
    dst.out_proj_w = register_param(bp + "attn.out_proj.weight", src.out_proj_w.clone());
    dst.out_proj_b = register_param(bp + "attn.out_proj.bias", src.out_proj_b.clone());
    dst.ln2_w = register_param(bp + "ln_2.weight", src.ln2_w.clone());
    dst.ln2_b = register_param(bp + "ln_2.bias", src.ln2_b.clone());
    dst.c_fc_w = register_param(bp + "mlp.c_fc.weight", src.c_fc_w.clone());
    dst.c_fc_b = register_param(bp + "mlp.c_fc.bias", src.c_fc_b.clone());
    dst.c_proj_w = register_param(bp + "mlp.c_proj.weight", src.c_proj_w.clone());
    dst.c_proj_b = register_param(bp + "mlp.c_proj.bias", src.c_proj_b.clone());
  }

  // ---------- 注册文本参数（Python 命名：prefix.clip.* 与 prefix.text_encoder.*）
  // Python 中两者共享同一组权重（state_dict 中两套 key 都保存），这里只注册
  // 一份 `prefix.clip.*`，加载 checkpoint 时跳过重复的 text_encoder 键。
  std::string tp = prefix + ".clip";
  tp_.token_embedding = register_param(tp + ".token_embedding.weight",
                                       raw_.token_embedding.clone());
  tp_.positional_embedding = register_param(tp + ".positional_embedding",
                                            raw_.positional_embedding.clone());
  tp_.ln_final_w = register_param(tp + ".ln_final.weight", raw_.ln_final_w.clone());
  tp_.ln_final_b = register_param(tp + ".ln_final.bias", raw_.ln_final_b.clone());
  tp_.text_projection = register_param(tp + ".text_projection", raw_.text_projection.clone());
  register_param(tp + ".logit_scale", raw_.logit_scale.clone());
  tp_.blocks.resize(num_text_layers_);
  for (int64_t i = 0; i < num_text_layers_; ++i) {
    std::string bp = tp + ".transformer.resblocks." + std::to_string(i) + ".";
    const auto& src = raw_.text_blocks[i];
    auto& dst = tp_.blocks[i];
    dst.ln1_w = register_param(bp + "ln_1.weight", src.ln1_w.clone());
    dst.ln1_b = register_param(bp + "ln_1.bias", src.ln1_b.clone());
    dst.in_proj_w = register_param(bp + "attn.in_proj_weight", src.in_proj_w.clone());
    dst.in_proj_b = register_param(bp + "attn.in_proj_bias", src.in_proj_b.clone());
    dst.out_proj_w = register_param(bp + "attn.out_proj.weight", src.out_proj_w.clone());
    dst.out_proj_b = register_param(bp + "attn.out_proj.bias", src.out_proj_b.clone());
    dst.ln2_w = register_param(bp + "ln_2.weight", src.ln2_w.clone());
    dst.ln2_b = register_param(bp + "ln_2.bias", src.ln2_b.clone());
    dst.c_fc_w = register_param(bp + "mlp.c_fc.weight", src.c_fc_w.clone());
    dst.c_fc_b = register_param(bp + "mlp.c_fc.bias", src.c_fc_b.clone());
    dst.c_proj_w = register_param(bp + "mlp.c_proj.weight", src.c_proj_w.clone());
    dst.c_proj_b = register_param(bp + "mlp.c_proj.bias", src.c_proj_b.clone());
  }

  // Python 中 text_encoder 与 clip 文本塔共享同一组权重，并会在 state_dict 中以
  // backbone.text_encoder.* 重复保存；这里注册别名（共享同一底层张量），以
  // 保持与 Python checkpoint 完全兼容。
  {
    std::string te = prefix + ".text_encoder";
    register_param(te + ".positional_embedding", tp_.positional_embedding);
    register_param(te + ".ln_final.weight", tp_.ln_final_w);
    register_param(te + ".ln_final.bias", tp_.ln_final_b);
    register_param(te + ".text_projection", tp_.text_projection);
    register_param(te + ".token_embedding.weight", tp_.token_embedding);
    for (int64_t i = 0; i < num_text_layers_; ++i) {
      std::string sp = tp + ".transformer.resblocks." + std::to_string(i) + ".";
      std::string dp = te + ".transformer.resblocks." + std::to_string(i) + ".";
      const auto& src = tp_.blocks[i];
      register_param(dp + "ln_1.weight", src.ln1_w);
      register_param(dp + "ln_1.bias", src.ln1_b);
      register_param(dp + "attn.in_proj_weight", src.in_proj_w);
      register_param(dp + "attn.in_proj_bias", src.in_proj_b);
      register_param(dp + "attn.out_proj.weight", src.out_proj_w);
      register_param(dp + "attn.out_proj.bias", src.out_proj_b);
      register_param(dp + "ln_2.weight", src.ln2_w);
      register_param(dp + "ln_2.bias", src.ln2_b);
      register_param(dp + "mlp.c_fc.weight", src.c_fc_w);
      register_param(dp + "mlp.c_fc.bias", src.c_fc_b);
      register_param(dp + "mlp.c_proj.weight", src.c_proj_w);
      register_param(dp + "mlp.c_proj.bias", src.c_proj_b);
    }
  }

  // ---------- 微调参数 + 随机初始化 ----------
  torch::NoGradGuard ng;
  if (visual_method_ == "lrpm") {
    lrpm_.clear();
    for (int64_t i = 0; i < num_visual_layers_; ++i) {
      lrpm_.push_back(std::make_unique<LRPM>(visual_width_, adapter_dim_,
                                             adapter_dropout_, adapter_scalar_, ""));
      // 把 LRPM 的参数以 Python 一致的完整命名合并进当前参数树
      add_submodule(*lrpm_.back(), prefix + ".lrpm_modules." + std::to_string(i));
    }
    auto opts_f = torch::TensorOptions().dtype(torch::kFloat32).device(device);
    init_p_a_ = register_param(prefix + ".init_p_a",
                               (torch::randn({1, 1, visual_width_}, opts_f) * 0.02).clone());
    init_p_o_ = register_param(prefix + ".init_p_o",
                               (torch::randn({1, 1, visual_width_}, opts_f) * 0.02).clone());
  }
  if (visual_method_ == "adapter") {
    int64_t n = 2 * num_visual_layers_;
    auto opts_f = torch::TensorOptions().dtype(torch::kFloat32).device(device);
    for (int64_t i = 0; i < n; ++i) {
      std::string ap = prefix + ".additional_visual_params." + std::to_string(i);
      auto dw = torch::empty({adapter_dim_, visual_width_}, opts_f);
      torch::nn::init::kaiming_uniform_(dw, std::sqrt(5.0));
      adapter_down_w_.push_back(register_param(ap + ".down_proj.weight", dw));
      adapter_down_b_.push_back(register_param(ap + ".down_proj.bias",
                                               torch::zeros({adapter_dim_}, opts_f)));
      adapter_up_w_.push_back(register_param(ap + ".up_proj.weight",
                                             torch::zeros({visual_width_, adapter_dim_}, opts_f)));
      adapter_up_b_.push_back(register_param(ap + ".up_proj.bias",
                                             torch::zeros({visual_width_}, opts_f)));
    }
  }
  if (visual_method_ == "lora") {
    auto opts_f = torch::TensorOptions().dtype(torch::kFloat32).device(device);
    for (int64_t i = 0; i < num_visual_layers_; ++i) {
      for (int64_t j = 0; j < 4; ++j) {
        std::string lp = prefix + ".lora_modules." + std::to_string(i * 4 + j);
        auto a = torch::empty({lora_rank_, visual_width_}, opts_f);
        torch::nn::init::kaiming_uniform_(a, std::sqrt(5.0));
        lora_a_w_.push_back(register_param(lp + ".lora_A.weight", a));
        lora_b_w_.push_back(register_param(lp + ".lora_B.weight",
                                           torch::zeros({visual_width_, lora_rank_}, opts_f)));
      }
    }
  }

  // 文本 prompt tuner 参数（在 set_text_vocab 时初始化形状）
  apply_finetune_freeze();
}

void CLIP2::apply_finetune_freeze() {
  // 1) 所有参数先设为 requires_grad=false。
  //    text_method == "prompt" 时 text_encoder 共享权重冻结（Python 中
  //    PromptTuner 参数独立注册在 prompt_tuner 下，不在 clip 主干里）。
  for (auto& kv : params_) {
    if (kv.second.is_leaf()) kv.second.set_requires_grad(false);
  }
  // 2) 视觉微调：partial 解冻最后 K 层
  if (visual_method_ == "partial") {
    int64_t start = std::max<int64_t>(0, num_visual_layers_ - finetune_layers_);
    std::string vp = prefix_ + ".clip.visual.transformer.resblocks.";
    for (auto& kv : params_) {
      for (int64_t i = start; i < num_visual_layers_; ++i) {
        std::string pred = vp + std::to_string(i) + ".";
        if (kv.first.rfind(pred, 0) == 0 && kv.second.is_leaf()) {
          kv.second.set_requires_grad(true);
        }
      }
    }
  }
  // 3) LRPM / adapter / lora 参数可训练
  auto unfreeze_prefix = [&](const std::string& pre) {
    for (auto& kv : params_) {
      if (kv.first.rfind(pre, 0) == 0 && kv.second.is_leaf()) {
        kv.second.set_requires_grad(true);
      }
    }
  };
  if (visual_method_ == "lrpm") {
    unfreeze_prefix(prefix_ + ".lrpm_modules.");
    unfreeze_prefix(prefix_ + ".init_p_a");
    unfreeze_prefix(prefix_ + ".init_p_o");
  }
  if (visual_method_ == "adapter") {
    unfreeze_prefix(prefix_ + ".additional_visual_params.");
  }
  if (visual_method_ == "lora") {
    unfreeze_prefix(prefix_ + ".lora_modules.");
  }
  // 4) prompt tuner 参数可训练（由 set_text_vocab 注册）
  if (text_method_ == "prompt" && tuner_initialized_) {
    unfreeze_prefix(prefix_ + ".prompt_tuner.");
  }
}

// -----------------------------------------------------------------------------
//  视觉前向
// -----------------------------------------------------------------------------
namespace {

/// 视觉块 LLN 注意力的 SDPA 版本（NLD 布局）
torch::Tensor visual_attn_nld(const torch::Tensor& x,
                              const torch::Tensor& ln1_w,
                              const torch::Tensor& ln1_b,
                              const torch::Tensor& in_proj_w,
                              const torch::Tensor& in_proj_b,
                              const torch::Tensor& out_proj_w,
                              const torch::Tensor& out_proj_b,
                              int64_t n_heads,
                              const c10::optional<torch::Tensor>& attn_mask) {
  const int64_t B = x.size(0), N = x.size(1), C = x.size(2);
  auto h = clip_layer_norm(x, ln1_w, ln1_b);
  auto qkv = linear_op(h, in_proj_w, in_proj_b);
  auto chunks = qkv.chunk(3, -1);
  const int64_t hd = C / n_heads;
  auto reshape = [&](torch::Tensor t) {
    return t.view({B, N, n_heads, hd}).transpose(1, 2);
  };
  auto q = reshape(chunks[0]), k = reshape(chunks[1]), v = reshape(chunks[2]);
  auto out = sdpa(q, k, v, attn_mask);
  out = out.transpose(1, 2).contiguous().view({B, N, C});
  return linear_op(out, out_proj_w, out_proj_b);
}

}  // namespace

torch::Tensor CLIP2::lora_attention(int64_t i, torch::Tensor x) {
  const int64_t B = x.size(0), N = x.size(1), C = x.size(2);
  const auto& blk = vp_.blocks[i];
  auto h = clip_layer_norm(x, blk.ln1_w, blk.ln1_b);
  auto q = torch::nn::functional::linear(
      h, blk.in_proj_w.narrow(0, 0, C), blk.in_proj_b.narrow(0, 0, C));
  auto k = torch::nn::functional::linear(
      h, blk.in_proj_w.narrow(0, C, C), blk.in_proj_b.narrow(0, C, C));
  auto v = torch::nn::functional::linear(
      h, blk.in_proj_w.narrow(0, 2 * C, C), blk.in_proj_b.narrow(0, 2 * C, C));
  const double scaling = lora_alpha_ / static_cast<double>(lora_rank_);
  auto add_lora = [&](torch::Tensor base, int64_t idx) {
    auto a = lora_a_w_[i * 4 + idx];
    auto b = lora_b_w_[i * 4 + idx];
    auto la = linear_op(h, a, torch::Tensor());
    auto lb = linear_op(la, b, torch::Tensor());
    return base + lb * scaling;
  };
  q = add_lora(q, 0);
  k = add_lora(k, 1);
  v = add_lora(v, 2);
  const int64_t n_heads = 16;
  const int64_t hd = C / n_heads;
  auto reshape = [&](torch::Tensor t) {
    return t.view({B, N, n_heads, hd}).transpose(1, 2);
  };
  auto out = sdpa(reshape(q), reshape(k), reshape(v), c10::nullopt);
  out = out.transpose(1, 2).contiguous().view({B, N, C});
  auto out_proj = linear_op(out, blk.out_proj_w, blk.out_proj_b);
  auto lora_out = linear_op(
      linear_op(out, lora_a_w_[i * 4 + 3], torch::Tensor()),
      lora_b_w_[i * 4 + 3], torch::Tensor());
  return out_proj + lora_out * scaling;
}

torch::Tensor CLIP2::visual_block_forward(int64_t i, torch::Tensor x,
                                          torch::Tensor& p_a, torch::Tensor& p_o) {
  const auto& blk = vp_.blocks[i];
  // 头数推断：CLIP ViT 通常 width/64
  const int64_t n_heads = visual_width_ / 64;
  if (visual_method_ == "lora") {
    auto attn_out = lora_attention(i, x);
    x = x + attn_out;
    x = x + clip_mlp_nld(x, blk.ln2_w, blk.ln2_b, blk.c_fc_w, blk.c_fc_b,
                         blk.c_proj_w, blk.c_proj_b);
    return x;
  }
  if (visual_method_ == "lrpm") {
    // Plan B: SA → FFN on ALL tokens → LRPM on post-SA
    // p_a / p_o 形状 [B, 1, C]
    auto p_tok = torch::cat({p_a, p_o}, 1);  // [B, 2, C]
    auto x_with = torch::cat({p_tok, x}, 1);  // [B, 2+N, C]
    const int64_t L = x_with.size(1);
    // 因果掩码 + p_a⟂p_o（[0,1] 与 [1,0] 屏蔽）
    auto mask = torch::zeros({L, L}, x_with.options());
    mask.index_put_({0, 1}, -std::numeric_limits<double>::infinity());
    mask.index_put_({1, 0}, -std::numeric_limits<double>::infinity());
    auto attn_out = visual_attn_nld(x_with, blk.ln1_w, blk.ln1_b,
                                    blk.in_proj_w, blk.in_proj_b,
                                    blk.out_proj_w, blk.out_proj_b,
                                    n_heads, mask);
    auto x_sa = x_with + attn_out;
    auto x_sa_patches = x_sa.narrow(1, 2, x_sa.size(1) - 2);  // [B, N, C]
    auto x_ffn = clip_mlp_nld(x_sa_patches, blk.ln2_w, blk.ln2_b,
                              blk.c_fc_w, blk.c_fc_b, blk.c_proj_w, blk.c_proj_b);
    auto [lrpm_x, f_a, f_o] = lrpm_[i]->forward(x_sa_patches);
    // 层累积 prompt：p_n = (n-1)/n * p_{n-1} + 1/n * f_n（非末层 detach）
    double n = static_cast<double>(i + 1);
    if (i < num_visual_layers_ - 1) {
      p_a = ((n - 1.0) / n) * p_a.detach() + (1.0 / n) * f_a.detach();
      p_o = ((n - 1.0) / n) * p_o.detach() + (1.0 / n) * f_o.detach();
    } else {
      p_a = ((n - 1.0) / n) * p_a.detach() + (1.0 / n) * f_a;
      p_o = ((n - 1.0) / n) * p_o.detach() + (1.0 / n) * f_o;
    }
    return x_ffn + lrpm_x + x_sa_patches;
  }
  if (visual_method_ == "adapter") {
    // MHA + adapter
    auto a1 = x;  // residual
    auto attn_in = visual_attn_nld(x, blk.ln1_w, blk.ln1_b, blk.in_proj_w,
                                   blk.in_proj_b, blk.out_proj_w, blk.out_proj_b,
                                   n_heads, c10::nullopt);
    // Python 中 adapter 作用于 block.attention 的输出（已含 out_proj），
    // 然后 x = attn + adapt + residual
    auto h_ad = x;
    auto ad = linear_op(h_ad, adapter_down_w_[i], adapter_down_b_[i]);
    ad = torch::relu(ad);
    ad = torch::dropout(ad, adapter_dropout_, training_);
    ad = linear_op(ad, adapter_up_w_[i], adapter_up_b_[i]) * adapter_scalar_;
    x = attn_in + ad + a1;
    // FFN + adapter
    auto i_ad = i + num_visual_layers_;
    auto residual = x;
    auto ffn = clip_mlp_nld(x, blk.ln2_w, blk.ln2_b, blk.c_fc_w, blk.c_fc_b,
                            blk.c_proj_w, blk.c_proj_b);
    auto ad2 = linear_op(x, adapter_down_w_[i_ad], adapter_down_b_[i_ad]);
    ad2 = torch::relu(ad2);
    ad2 = torch::dropout(ad2, adapter_dropout_, training_);
    ad2 = linear_op(ad2, adapter_up_w_[i_ad], adapter_up_b_[i_ad]) * adapter_scalar_;
    x = ffn + ad2 + residual;
    return x;
  }
  // none / partial
  auto attn_out = visual_attn_nld(x, blk.ln1_w, blk.ln1_b, blk.in_proj_w,
                                  blk.in_proj_b, blk.out_proj_w, blk.out_proj_b,
                                  n_heads, c10::nullopt);
  x = x + attn_out;
  x = x + clip_mlp_nld(x, blk.ln2_w, blk.ln2_b, blk.c_fc_w, blk.c_fc_b,
                       blk.c_proj_w, blk.c_proj_b);
  return x;
}

CLIP2::VisualOutput CLIP2::encode_image(const torch::Tensor& image,
                                        bool return_prompts) {
  const int64_t B = image.size(0);
  // conv1: [B,3,H,W] -> [B, C, grid, grid]
  auto x = torch::conv2d(image, vp_.conv1_w, c10::optional<torch::Tensor>(),
                         at::IntArrayRef({patch_size_, patch_size_}),
                         at::IntArrayRef({0, 0}), at::IntArrayRef({1, 1}), 1);
  x = x.reshape({B, visual_width_, -1}).permute({0, 2, 1});  // [B, N, C]
  auto cls = vp_.class_embedding.unsqueeze(0).unsqueeze(1).expand({B, 1, visual_width_});
  x = torch::cat({cls.to(x.dtype()), x}, 1);
  x = x + vp_.positional_embedding.to(x.dtype()).unsqueeze(0);
  x = clip_layer_norm(x, vp_.ln_pre_w, vp_.ln_pre_b);

  // LRPM prompts
  torch::Tensor p_a, p_o;
  if (visual_method_ == "lrpm") {
    p_a = init_p_a_.expand({B, 1, visual_width_});
    p_o = init_p_o_.expand({B, 1, visual_width_});
  }

  std::vector<torch::Tensor> selected;
  // 用 set 检查是否需要提取该层特征
  std::vector<bool> take(num_visual_layers_, false);
  for (int64_t l : resolved_layers_) take[l] = true;
  for (int64_t i = 0; i < num_visual_layers_; ++i) {
    x = visual_block_forward(i, x, p_a, p_o);
    if (take[i]) {
      auto xn = x;
      xn = clip_layer_norm(xn, vp_.ln_post_w, vp_.ln_post_b);
      xn = torch::matmul(xn, vp_.proj);
      selected.push_back(xn.narrow(1, 1, xn.size(1) - 1));  // 去 cls
    }
  }
  auto xn = clip_layer_norm(x, vp_.ln_post_w, vp_.ln_post_b);
  xn = torch::matmul(xn, vp_.proj);
  auto img_cls = xn.select(1, 0);
  torch::Tensor patch_feats;
  if (selected.empty()) patch_feats = xn.narrow(1, 1, xn.size(1) - 1);
  else if (selected.size() == 1) patch_feats = selected[0];
  else patch_feats = torch::cat(selected, 1);

  VisualOutput out;
  out.img_cls = img_cls;
  out.patch_feats = patch_feats;
  if (return_prompts && visual_method_ == "lrpm") {
    p_a = clip_layer_norm(p_a, vp_.ln_post_w, vp_.ln_post_b);
    p_o = clip_layer_norm(p_o, vp_.ln_post_w, vp_.ln_post_b);
    p_a = torch::matmul(p_a, vp_.proj);
    p_o = torch::matmul(p_o, vp_.proj);
    out.p_a = p_a;
    out.p_o = p_o;
    out.has_prompts = true;
  }
  return out;
}

// -----------------------------------------------------------------------------
//  文本前向：支持前缀 KV 共享
// -----------------------------------------------------------------------------
namespace {

/// 单个文本 transformer 块的前向（NLD）。
/// prefix_k / prefix_v: 可选 [B, P, H, hd]（或 [B, P, C]），来自上一层的 KV。
/// 若提供 prefix_k/v，则 suffix 对其做注意力（因果：suffix 只看前缀 + 自己）。
/// 返回输出 [B, S, C]；return_kv 时写出本层完整 K/V（含前缀）。
torch::Tensor text_block_forward_impl(
    torch::Tensor x, const CLIPRawWeights::Block& blk, int64_t n_heads,
    const torch::Tensor& causal_mask_suffix,  // [S, S] additive（-inf 上方）
    const c10::optional<torch::Tensor>& k_cache,  // [B, P, H, hd]
    const c10::optional<torch::Tensor>& v_cache,
    bool return_kv, torch::Tensor* k_out, torch::Tensor* v_out) {
  const int64_t B = x.size(0), S = x.size(1), C = x.size(2);
  const int64_t hd = C / n_heads;
  auto h = clip_layer_norm(x, blk.ln1_w, blk.ln1_b);
  auto qkv = linear_op(h, blk.in_proj_w, blk.in_proj_b);
  auto chunks = qkv.chunk(3, -1);
  auto q = chunks[0].view({B, S, n_heads, hd}).transpose(1, 2);
  auto k = chunks[1].view({B, S, n_heads, hd}).transpose(1, 2);
  auto v = chunks[2].view({B, S, n_heads, hd}).transpose(1, 2);

  torch::Tensor k_full = k, v_full = v;
  if (k_cache.has_value()) {
    k_full = torch::cat({*k_cache, k}, 2);  // [B,H,P+S,hd]
    v_full = torch::cat({*v_cache, v}, 2);
  }
  if (return_kv && k_out && v_out) {
    // 缓存布局与内部 K/V 一致：[B, H, P+S, hd]（便于后续 cat）
    *k_out = k_full.contiguous();
    *v_out = v_full.contiguous();
  }
  torch::Tensor out;
  if (k_cache.has_value() || S < k_full.size(2)) {
    // 带缓存：手动构造 additive 掩码拼接在右侧
    // 前缀位置全允许（仅禁止 p_a<->p_o，由上层保证前缀本身已计算），
    // suffix 内部使用因果掩码。
    const int64_t P = k_full.size(2) - S;
    auto mask = torch::zeros({S, P + S}, causal_mask_suffix.options());
    mask.slice(1, P, P + S).copy_(causal_mask_suffix);
    out = sdpa(q, k_full, v_full, mask);
  } else {
    out = sdpa(q, k_full, v_full, causal_mask_suffix);
  }
  out = out.transpose(1, 2).contiguous().view({B, S, C});
  out = linear_op(out, blk.out_proj_w, blk.out_proj_b);
  x = x + out;
  x = x + clip_mlp_nld(x, blk.ln2_w, blk.ln2_b, blk.c_fc_w, blk.c_fc_b,
                       blk.c_proj_w, blk.c_proj_b);
  return x;
}

}  // namespace

torch::Tensor CLIP2::text_forward_with_prefix(const torch::Tensor& prefix_x,
                                              const torch::Tensor& suffix_x,
                                              int64_t eos_index_in_suffix) {
  const int64_t n_heads = text_width_ / 64;  // CLIP text 宽度/64
  const int64_t S = suffix_x.size(1);
  auto causal = torch::zeros({S, S}, suffix_x.options());
  {
    // 上三角（不含对角线）置 -inf
    auto tri = torch::triu(torch::ones({S, S}, torch::TensorOptions()
                                                  .dtype(torch::kBool)
                                                  .device(suffix_x.device())), 1);
    causal.masked_fill_(tri, -std::numeric_limits<double>::infinity());
  }
  // 前缀 KV 缓存
  std::vector<torch::Tensor> kc, vc;
  torch::Tensor pref_out;
  const bool has_prefix = prefix_x.defined() && prefix_x.size(1) > 0;
  if (has_prefix) {
    const int64_t P = prefix_x.size(1);
    auto pref_causal = torch::zeros({P, P}, prefix_x.options());
    {
      auto tri = torch::triu(torch::ones({P, P}, torch::TensorOptions()
                                                    .dtype(torch::kBool)
                                                    .device(prefix_x.device())), 1);
      pref_causal.masked_fill_(tri, -std::numeric_limits<double>::infinity());
    }
    auto px = prefix_x;  // [1, P, C]
    for (int64_t l = 0; l < num_text_layers_; ++l) {
      torch::Tensor ko, vo;
      px = text_block_forward_impl(px, tp_.blocks[l], n_heads, pref_causal,
                                   c10::nullopt, c10::nullopt, true, &ko, &vo);
      kc.push_back(ko);
      vc.push_back(vo);
    }
    pref_out = px;
  }
  auto sx = suffix_x;
  const int64_t B = sx.size(0);
  for (int64_t l = 0; l < num_text_layers_; ++l) {
    c10::optional<torch::Tensor> kp, vp;
    if (has_prefix) {
      // 前缀缓存是 [1, P, H, hd] → expand 到 B
      kp = kc[l].expand({B, kc[l].size(1), kc[l].size(2), kc[l].size(3)});
      vp = vc[l].expand({B, vc[l].size(1), vc[l].size(2), vc[l].size(3)});
    }
    sx = text_block_forward_impl(sx, tp_.blocks[l], n_heads, causal, kp, vp,
                                 false, nullptr, nullptr);
  }
  sx = clip_layer_norm(sx, tp_.ln_final_w, tp_.ln_final_b);
  // 与 Python 一致：取 EOS 位置（ids.argmax，即最大 id 位置）
  auto eos = sx.select(1, eos_index_in_suffix);  // [B, C]
  return torch::matmul(eos, tp_.text_projection);
}

// -----------------------------------------------------------------------------
//  set_text_vocab / prompt tuner
// -----------------------------------------------------------------------------
void CLIP2::load_tokenizer(const std::string& bpe_path) {
  tokenizer_ = std::make_unique<SimpleTokenizer>(bpe_path);
  // 模板 token id 与 Python 一致：["a photo of x x", "a photo of x", "a photo of x"]
  comp_ids_ = tokenizer_->encode_batch({"a photo of x x"}, context_length_).select(0, 0);
  attr_ids_ = tokenizer_->encode_batch({"a photo of x"}, context_length_).select(0, 0);
  obj_ids_ = attr_ids_;
}

void CLIP2::init_prompt_tuner(const SimpleTokenizer& tok) {
  // 与 Python PromptTuner.init_params 一致
  auto device = tp_.token_embedding.device();
  auto prompt_ids = tok.encode_batch({"a photo of ", "a photo of ", "a photo of "},
                                     context_length_);
  prompt_ids = prompt_ids.to(device);
  // embedding: [3, ctx, C]
  auto embedding = tp_.token_embedding.index_select(0, prompt_ids.reshape({-1}))
                       .view({3, context_length_, text_width_});
  auto n_ctx = [&](const std::string& s) {
    std::istringstream is(s);
    std::string w;
    int c = 0;
    while (is >> w) ++c;
    return c;
  };
  const int64_t n0 = n_ctx("a photo of ");
  auto a_ctx = embedding.select(0, 1).narrow(0, 1, n0).clone();  // [n_ctx, C]
  auto o_ctx = embedding.select(0, 2).narrow(0, 1, n0).clone();
  auto c_ctx = embedding.select(0, 0).narrow(0, 1, n0).clone();

  // soft_a_o: 对 t_a + t_o 中每条文本求 token embedding（去除 sot/eot）均值
  std::vector<std::string> all = t_a_;
  all.insert(all.end(), t_o_.begin(), t_o_.end());
  auto tokenized = tok.encode_batch(all, context_length_).to(device);
  auto orig = tp_.token_embedding.index_select(0, tokenized.reshape({-1}))
                  .view({static_cast<int64_t>(all.size()), context_length_, text_width_});
  auto soft = torch::zeros({static_cast<int64_t>(all.size()), text_width_},
                           orig.options());
  torch::NoGradGuard ng;
  for (int64_t i = 0; i < static_cast<int64_t>(all.size()); ++i) {
    int64_t eos_idx = tokenized.select(0, i).argmax().item<int64_t>();
    auto slice = orig.select(0, i).narrow(0, 1, eos_idx - 1);
    soft.select(0, i).copy_(slice.mean(0));
  }
  auto dtype = torch::TensorOptions().dtype(torch::kFloat32).device(device);
  soft_a_o_ = register_param(prefix_ + ".prompt_tuner.soft_a_o", soft.detach().clone());
  a_ctx_ = register_param(prefix_ + ".prompt_tuner.a_ctx", a_ctx.detach().clone());
  o_ctx_ = register_param(prefix_ + ".prompt_tuner.o_ctx", o_ctx.detach().clone());
  c_ctx_ = register_param(prefix_ + ".prompt_tuner.c_ctx", c_ctx.detach().clone());
  tuner_initialized_ = true;
  (void)dtype;
}

void CLIP2::set_text_vocab(const std::vector<std::string>& t_a,
                           const std::vector<std::string>& t_o,
                           const torch::Tensor& all_id_pair,
                           const torch::Tensor& train_id_pair,
                           const SimpleTokenizer& tokenizer) {
  t_a_ = t_a;
  t_o_ = t_o;
  all_id_pair_ = all_id_pair;
  train_id_pair_ = train_id_pair;
  offset_ = static_cast<int64_t>(t_a.size());
  has_vocab_ = true;
  // 加载 tokenizer（bpe 文件位于仓库 clip_modules/ 下）
  if (!tokenizer_) {
    std::string bpe;
    {
      // 尝试常见相对/绝对路径
      const char* env = std::getenv("QUADDEC_BPE_PATH");
      if (env) bpe = env;
      else {
        for (const char* cand : {
                 "../clip_modules/bpe_simple_vocab_16e6.txt.gz",
                 "clip_modules/bpe_simple_vocab_16e6.txt.gz",
                 "/home/gysj_yzc/repo/QuadDec/clip_modules/bpe_simple_vocab_16e6.txt.gz"}) {
          if (std::filesystem::exists(cand)) { bpe = cand; break; }
        }
      }
    }
    if (bpe.empty()) throw std::runtime_error("CLIP2: 找不到 bpe_simple_vocab_16e6.txt.gz");
    load_tokenizer(bpe);
  }
  if (text_method_ == "prompt") {
    init_prompt_tuner(*tokenizer_);
    apply_finetune_freeze();
  } else {
    // 非 prompt 模式：预先计算 soft_a_o（与 Python construct_soft_prompt 一致）
    auto device = tp_.token_embedding.device();
    std::vector<std::string> all = t_a_;
    all.insert(all.end(), t_o_.begin(), t_o_.end());
    auto tokenized = tokenizer_->encode_batch(all, context_length_).to(device);
    auto orig = tp_.token_embedding.index_select(0, tokenized.reshape({-1}))
                    .view({static_cast<int64_t>(all.size()), context_length_, text_width_});
    auto soft = torch::zeros({static_cast<int64_t>(all.size()), text_width_},
                             orig.options());
    for (int64_t i = 0; i < static_cast<int64_t>(all.size()); ++i) {
      int64_t eos_idx = tokenized.select(0, i).argmax().item<int64_t>();
      auto slice = orig.select(0, i).narrow(0, 1, eos_idx - 1);
      soft.select(0, i).copy_(slice.mean(0));
    }
    soft_a_o_fixed_ = soft.detach();
  }
}

// -----------------------------------------------------------------------------
//  文本编码（构造 token 嵌入）
// -----------------------------------------------------------------------------
namespace {

}  // namespace

torch::Tensor CLIP2::encode_tokens(const torch::Tensor& ids,
                                   const c10::optional<torch::Tensor>& token_tensors,
                                   bool enable_pos_emb) {
  // 单序列前向（无前缀缓存）：用于测试 / 与小批量
  const int64_t B = ids.size(0);
  const int64_t ctx = ids.size(1);
  torch::Tensor x;
  if (token_tensors.has_value()) {
    x = *token_tensors;
  } else {
    x = tp_.token_embedding.index_select(0, ids.reshape({-1}))
            .view({B, ctx, text_width_});
  }
  if (enable_pos_emb) {
    x = x + tp_.positional_embedding.narrow(0, 0, ctx).unsqueeze(0);
  }
  auto mask = torch::zeros({ctx, ctx}, x.options());
  {
    auto tri = torch::triu(torch::ones({ctx, ctx}, torch::TensorOptions()
                                                  .dtype(torch::kBool)
                                                  .device(x.device())), 1);
    mask.masked_fill_(tri, -std::numeric_limits<double>::infinity());
  }
  const int64_t n_heads = text_width_ / 64;
  for (int64_t l = 0; l < num_text_layers_; ++l) {
    x = text_block_forward_impl(x, tp_.blocks[l], n_heads, mask, c10::nullopt,
                                c10::nullopt, false, nullptr, nullptr);
  }
  x = clip_layer_norm(x, tp_.ln_final_w, tp_.ln_final_b);
  auto eos = x.gather(1, ids.argmax(-1).view({B, 1, 1}).expand({B, 1, x.size(2)}))
                 .squeeze(1);
  auto out = torch::matmul(eos, tp_.text_projection);
  return out;
}

torch::Tensor CLIP2::encode_text_tokens(
    const torch::Tensor& ids,
    const c10::optional<torch::Tensor>& token_tensors) {
  auto out = encode_tokens(ids, token_tensors, /*enable_pos_emb=*/true);
  return torch::nn::functional::normalize(
      out, torch::nn::functional::NormalizeFuncOptions().dim(-1).eps(1e-8));
}

CLIP2::VocabText CLIP2::encode_vocab_text_features(
    const torch::Tensor& pair_idx, bool training_mode, bool with_grad) {
  if (!has_vocab_) {
    throw std::runtime_error("CLIP2: set_text_vocab() 必须先于词表编码调用");
  }
  const auto device = tp_.token_embedding.device();
  auto pid = pair_idx.to(device);
  auto attr_idx = pid.select(1, 0);
  auto obj_idx = pid.select(1, 1);

  std::unique_ptr<torch::NoGradGuard> ng;
  if (!with_grad) {
    ng = std::make_unique<torch::NoGradGuard>();
  }
  // prompt 专用混合精度作用域（仅当启用 use_prompt_amp 且 CUDA 张量时生效）
  std::unique_ptr<PromptAmpScope> amp_scope;
  if (use_prompt_amp_ && device.is_cuda()) {
    amp_scope = std::make_unique<PromptAmpScope>(true, prompt_amp_dtype_);
  }

  torch::Tensor soft_a_o, a_ctx, o_ctx, c_ctx;
  if (text_method_ == "prompt") {
    soft_a_o = soft_a_o_;
    a_ctx = a_ctx_;
    o_ctx = o_ctx_;
    c_ctx = c_ctx_;
    if (attr_dropout_ > 0.0) {
      soft_a_o = torch::dropout(soft_a_o, attr_dropout_, training_mode);
    }
  } else {
    soft_a_o = soft_a_o_fixed_;
    // 非 prompt 模式：上下文嵌入从 token_embedding 取固定值
    auto prompt_ids = tokenizer_ ? tokenizer_->encode_batch(
        {"a photo of ", "a photo of ", "a photo of "}, context_length_).to(device)
                                 : torch::Tensor();
    auto emb = tp_.token_embedding.index_select(0, prompt_ids.reshape({-1}))
                   .view({3, context_length_, text_width_});
    const int64_t n0 = 3;  // "a photo of " 的 token 数
    c_ctx = emb.select(0, 0).narrow(0, 1, n0).clone();
    a_ctx = emb.select(0, 1).narrow(0, 1, n0).clone();
    o_ctx = emb.select(0, 2).narrow(0, 1, n0).clone();
  }

  // attr / obj 文本特征：使用固定模板 token ids（"a photo of x"），
  // 并把 soft_a_o / prompt ctx 写入占位位置（与 Python construct_token_tensors
  // 完全一致——注意 Python 不是对每个词单独分词，而是统一模板 + 覆盖）。
  const int64_t K_a = static_cast<int64_t>(t_a_.size());
  const int64_t K_o = static_cast<int64_t>(t_o_.size());
  // 共享前缀的文本编码（性能优化）：
  //   CLIP 文本塔是因果注意力，EOS 位置之后 token 对 EOS 输出无影响，
  //   因此只计算到 EOS 为止（原 context_length=8 含 padding 被裁掉）。
  //   同时把模板前缀 [sot, ctx..., of] 只前向一次（1 行），后缀 [x, eos]
  //   批量 K 行与缓存 KV 做注意力，避免对 K 行重复计算前缀。
  auto encode_template_batch = [&](const torch::Tensor& tmpl_ids,  // [ctx] long (CPU)
                                   int64_t K, bool is_attr,
                                   const torch::Tensor& soft_override) {
    auto tmpl = tmpl_ids.to(device);
    const int64_t eos_pos = tmpl.argmax().item<int64_t>();
    const int64_t seq_len = eos_pos + 1;  // 只算到 eos（含）
    // 前缀：[0, eos_pos-1) 即 eos 之前的全部 token（含 ctx 覆盖与 x 占位前）
    // 实际上 attr/obj 模板为 [sot, a, photo, of, x, eot, 0, 0]，eos_pos=5,
    // 前缀 = [0..4) 4 个 token 后接 x (pos4) 与 eot (pos5)。
    const int64_t prefix_len = eos_pos - 1;  // eos_pos-1 = x 的位置
    auto emb = tp_.token_embedding.index_select(
                   0, tmpl.narrow(0, 0, seq_len).reshape({-1}))
                   .view({1, seq_len, text_width_});
    // 覆盖 ctx（位置 1..1+n_ctx）与 x 位置（eos_pos-1）
    if (is_attr) {
      emb.select(1, eos_pos - 1).copy_(soft_override.narrow(0, 0, K_a).mean(0, true));
      emb.narrow(1, 1, a_ctx.size(0)).copy_(a_ctx.unsqueeze(0));
    } else {
      emb.select(1, eos_pos - 1).copy_(soft_override.narrow(0, offset_, K_o).mean(0, true));
      emb.narrow(1, 1, o_ctx.size(0)).copy_(o_ctx.unsqueeze(0));
    }
    // 前缀嵌入（1 行，不含 x 与 eos）
    auto prefix_x = emb.narrow(1, 0, prefix_len)
                        + tp_.positional_embedding.narrow(0, 0, prefix_len).unsqueeze(0);
    // 后缀 [K, 2, C]：x（每行不同 soft_a_o）与 eos
    auto suffix_ids = tmpl.narrow(0, prefix_len, seq_len - prefix_len)
                          .unsqueeze(0).expand({K, seq_len - prefix_len});
    auto suffix = tp_.token_embedding.index_select(0, suffix_ids.reshape({-1}))
                      .view({K, seq_len - prefix_len, text_width_});
    if (is_attr) {
      suffix.select(1, 0).copy_(soft_override.narrow(0, 0, K_a));
    } else {
      suffix.select(1, 0).copy_(soft_override.narrow(0, offset_, K_o));
    }
    suffix = suffix + tp_.positional_embedding.narrow(0, prefix_len, seq_len - prefix_len)
                          .unsqueeze(0);
    auto raw = text_forward_with_prefix(prefix_x, suffix,
                                        /*eos_index_in_suffix=*/1);
    return torch::nn::functional::normalize(
        raw, torch::nn::functional::NormalizeFuncOptions().dim(-1).eps(1e-8));
  };
  auto t_a_feat = encode_template_batch(attr_ids_, K_a, true, soft_a_o);
  auto t_o_feat = encode_template_batch(obj_ids_, K_o, false, soft_a_o);

  // 组合文本特征：按 pair_idx 行序，使用前缀共享优化：
  // 所有组合共享前缀 "a photo of x x" 的 [sot, a, photo, of] 这 4 个 token
  // （第一个 x 在位置 4? 实际模板 "a photo of x x" token 为:
  //   [sot, a, photo, of, x, x, eot] → 前缀 = 前 4 个（sot..of），
  //   suffix = [x, x, eot]（3 个），其中 x 每行填入 soft_a_o[attr] / soft_a_o[obj]）。
  const int64_t K_p = pid.size(0);
  auto comp_ids = tokenizer_->encode_batch({"a photo of x x"}, context_length_).select(0, 0).to(device);
  // 确定 eos 位置：argmax
  const int64_t eos_pos = comp_ids.argmax().item<int64_t>();
  // 前缀长度 = eos_pos - 2（x x 之前的模板 token 数）
  const int64_t prefix_len = eos_pos - 2;  // 4
  auto emb_all = tp_.token_embedding.index_select(0, comp_ids.reshape({-1}))
                     .view({1, context_length_, text_width_});
  auto prefix_tok = emb_all.narrow(1, 0, prefix_len)  // [1, P, C]
                        .clone();
  // 先替换 c_ctx（位置 1..1+len(c_ctx)），再加位置编码——与 Python
  // construct_token_tensors（先构造 token_tensor）→ text_encoder（再加位置编码）
  // 的顺序一致。
  const int64_t n_ctx = c_ctx.size(0);
  prefix_tok.narrow(1, 1, n_ctx).copy_(c_ctx.unsqueeze(0).to(prefix_tok.dtype()));
  prefix_tok = prefix_tok + tp_.positional_embedding.narrow(0, 0, prefix_len).unsqueeze(0);

  // 构造 suffix 的嵌入 [K_p, S, C]：
  // 因果注意力下 EOS 之后的 padding 对 EOS 输出无影响，只算到 EOS 为止
  // （S = eos_pos - prefix_len + 1，原为 context_length - prefix_len）。
  const int64_t S = eos_pos - prefix_len + 1;
  auto suffix_ids = comp_ids.narrow(0, prefix_len, S).unsqueeze(0).expand({K_p, S});
  auto suffix = tp_.token_embedding.index_select(0, suffix_ids.reshape({-1}))
                    .view({K_p, S, text_width_});
  // 位置 0,1（对应原 token 位置 prefix_len, prefix_len+1）写入 soft_a_o
  suffix.select(1, 0).copy_(soft_a_o.index_select(0, attr_idx));
  suffix.select(1, 1).copy_(soft_a_o.index_select(0, obj_idx + offset_));
  suffix = suffix + tp_.positional_embedding.narrow(0, prefix_len, S).unsqueeze(0);

  // 后缀前向（带前缀 KV 缓存）
  auto t_c_raw = text_forward_with_prefix(prefix_tok, suffix,
                                          eos_pos - prefix_len);
  auto t_c_feat = torch::nn::functional::normalize(
      t_c_raw, torch::nn::functional::NormalizeFuncOptions().dim(-1).eps(1e-8));
  (void)K_a;
  (void)K_p;
  return VocabText{t_a_feat, t_o_feat, t_c_feat};
}

bool CLIP2::get_vocab_text_features(int64_t epoch_id, bool training,
                                    VocabText& out) {
  if (text_method_ != "prompt") return false;
  if (training) {
    // 训练期每步重算（t_c 按 train_id_pair 行序）
    out = encode_vocab_text_features(train_id_pair_, true, true);
    return true;
  }
  if (has_eval_cache_ && eval_cache_epoch_ == epoch_id) {
    out = eval_cache_;
    return true;
  }
  eval_cache_ = encode_vocab_text_features(all_id_pair_, false, false);
  eval_cache_epoch_ = epoch_id;
  has_eval_cache_ = true;
  out = eval_cache_;
  return true;
}

std::map<std::string, torch::Tensor> CLIP2::prompt_tuner_params() const {
  return {{"soft_a_o", soft_a_o_}, {"a_ctx", a_ctx_}, {"o_ctx", o_ctx_},
          {"c_ctx", c_ctx_}};
}

}  // namespace quaddec
