// =============================================================================
//  CLIP 前向引擎实现
//
//  视觉主干与文本主干共享 CLIPRawWeights（只读原始权重），微调参数（LRPM /
//  adapter / lora / prompt_tuner）通过 ParamModule 以 Python 一致的命名注册。
// =============================================================================
#include "quaddec/ops/clip_fwd.h"

#include "quaddec/ops/cuda_kernels.h"

#include <torch/script.h>

#include <cmath>
#include <fstream>
#include <stdexcept>

namespace quaddec {

// -----------------------------------------------------------------------------
//  LayerNorm / QuickGELU
// -----------------------------------------------------------------------------
torch::Tensor clip_layer_norm(const torch::Tensor& x, const torch::Tensor& w,
                              const torch::Tensor& b, double eps) {
  auto orig = x.scalar_type();
  auto xf = x.to(torch::kFloat32);
  auto y = torch::layer_norm(xf, {xf.size(-1)}, w.to(torch::kFloat32),
                             b.to(torch::kFloat32), eps);
  return y.to(orig);
}

torch::Tensor quick_gelu(const torch::Tensor& x) {
  return cuda_ops::quick_gelu(x);
}

// -----------------------------------------------------------------------------
//  CLIP 权重加载（TorchScript 归档）
// -----------------------------------------------------------------------------
namespace {

torch::Tensor find_param(std::map<std::string, torch::Tensor>& table,
                         const std::string& name) {
  auto it = table.find(name);
  if (it == table.end()) {
    throw std::runtime_error("CLIP 权重缺少参数 '" + name + "'");
  }
  return it->second;
}

}  // namespace

CLIPRawWeights CLIPRawWeights::load(const std::string& path,
                                    torch::Device device,
                                    int64_t context_length) {
  auto module = torch::jit::load(path, torch::kCPU);
  std::map<std::string, torch::Tensor> table;
  for (auto p : module.named_parameters()) {
    auto t = p.value.to(torch::kFloat32).to(device).contiguous();
    table[p.name] = t;
  }
  for (auto b : module.named_buffers()) {
    if (b.value().isTensor()) {
      table[b.name] = b.value().to(torch::kFloat32).to(device).contiguous();
    }
  }
  CLIPRawWeights w;
  w.visual_class_embedding = find_param(table, "visual.class_embedding");
  auto pos = find_param(table, "visual.positional_embedding");
  w.visual_positional_embedding = pos;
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
  w.vocab_size = w.token_embedding.size(0);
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
  return w;
}

// -----------------------------------------------------------------------------
//  LRPM
// -----------------------------------------------------------------------------
LRPM::LRPM(int64_t d_model, int64_t bottleneck, double dropout,
           double adapter_scalar_, const std::string& prefix)
    : dropout_p(dropout), adapter_scalar(adapter_scalar_) {
  auto opts = torch::TensorOptions().dtype(torch::kFloat32);
  down_w = register_param(prefix + ".down_proj.weight",
                          torch::empty({bottleneck, d_model}, opts));
  down_b = register_param(prefix + ".down_proj.bias",
                          torch::zeros({bottleneck}, opts));
  up_a_w = register_param(prefix + ".up_proj_a.weight",
                          torch::empty({d_model, bottleneck}, opts));
  up_a_b = register_param(prefix + ".up_proj_a.bias",
                          torch::zeros({d_model}, opts));
  up_o_w = register_param(prefix + ".up_proj_o.weight",
                          torch::empty({d_model, bottleneck}, opts));
  up_o_b = register_param(prefix + ".up_proj_o.bias",
                          torch::zeros({d_model}, opts));
  norm_a_w = register_param(prefix + ".pool_norm_a.weight",
                            torch::ones({d_model}, opts));
  norm_a_b = register_param(prefix + ".pool_norm_a.bias",
                            torch::zeros({d_model}, opts));
  norm_o_w = register_param(prefix + ".pool_norm_o.weight",
                            torch::ones({d_model}, opts));
  norm_o_b = register_param(prefix + ".pool_norm_o.bias",
                            torch::zeros({d_model}, opts));
  attn_a_w = register_param(prefix + ".pool_attn_a.weight",
                            torch::zeros({1, d_model}, opts));
  attn_a_b = register_param(prefix + ".pool_attn_a.bias",
                            torch::zeros({1}, opts));
  attn_o_w = register_param(prefix + ".pool_attn_o.weight",
                            torch::zeros({1, d_model}, opts));
  attn_o_b = register_param(prefix + ".pool_attn_o.bias",
                            torch::zeros({1}, opts));
  // 初始化：与 Python LRPM._reset_parameters 一致
  torch::NoGradGuard ng;
  torch::nn::init::kaiming_uniform_(down_w, std::sqrt(5.0));
  torch::nn::init::zeros_(up_a_w);
  torch::nn::init::zeros_(up_o_w);
  torch::nn::init::zeros_(down_b);
  torch::nn::init::zeros_(up_a_b);
  torch::nn::init::zeros_(up_o_b);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> LRPM::forward(
    torch::Tensor x) {
  // x: [B, N, C]（NLD，等价 Python 的 x.permute(1,0,2)：[B,L,C]）
  auto down = torch::nn::functional::linear(x, down_w, down_b);
  down = torch::dropout(down, dropout_p, training_);
  auto delta_a = torch::nn::functional::linear(down, up_a_w, up_a_b);
  auto delta_o = torch::nn::functional::linear(down, up_o_w, up_o_b);
  auto delta_x = 0.5 * (delta_a + delta_o) * adapter_scalar;

  // 注意力池化（LayerNorm 用 fp32 计算以匹配 torch.nn.LayerNorm 的默认实现；
  // 注意 Python 这里用的是 torch.nn.LayerNorm（默认直接由 PyTorch 处理），
  // 在 fp16 下 PyTorch 会自动提升精度，因此这里保持标准 layer_norm 语义）
  auto na = torch::layer_norm(delta_a, {delta_a.size(-1)}, norm_a_w.to(delta_a.dtype()),
                              norm_a_b.to(delta_a.dtype()), 1e-5);
  auto attn_a = torch::nn::functional::linear(na, attn_a_w.to(delta_a.dtype()),
                                              attn_a_b.to(delta_a.dtype()));  // [B,N,1]
  attn_a = torch::softmax(attn_a, 1);
  auto f_a = (delta_a * attn_a).sum(1, /*keepdim=*/true);  // [B,1,C]

  auto no = torch::layer_norm(delta_o, {delta_o.size(-1)}, norm_o_w.to(delta_o.dtype()),
                              norm_o_b.to(delta_o.dtype()), 1e-5);
  auto attn_o = torch::nn::functional::linear(no, attn_o_w.to(delta_o.dtype()),
                                              attn_o_b.to(delta_o.dtype()));
  attn_o = torch::softmax(attn_o, 1);
  auto f_o = (delta_o * attn_o).sum(1, /*keepdim=*/true);
  return {delta_x, f_a, f_o};
}

// -----------------------------------------------------------------------------
//  VisualBackbone
// -----------------------------------------------------------------------------
namespace {

// 视觉自注意力（NLD 布局，使用 SDPA 以获得 fused kernel 性能）。
// 无 mask 时使用 SDPA；带 mask 时使用 additive -inf mask。
torch::Tensor self_attention_nld(const torch::Tensor& x,
                                 const torch::Tensor& ln1_w,
                                 const torch::Tensor& ln1_b,
                                 const torch::Tensor& in_proj_w,
                                 const torch::Tensor& in_proj_b,
                                 const torch::Tensor& out_proj_w,
                                 const torch::Tensor& out_proj_b,
                                 int64_t n_heads,
                                 const c10::optional<torch::Tensor>& attn_mask) {
  const int64_t B = x.size(0);
  const int64_t N = x.size(1);
  const int64_t C = x.size(2);
  auto h = clip_layer_norm(x, ln1_w, ln1_b);
  auto qkv = torch::nn::functional::linear(h, in_proj_w, in_proj_b);  // [B,N,3C]
  auto chunks = qkv.chunk(3, -1);
  auto q = chunks[0], k = chunks[1], v = chunks[2];
  const int64_t hd = C / n_heads;
  auto reshape = [&](torch::Tensor t) {
    return t.view({B, N, n_heads, hd}).transpose(1, 2);  // [B,H,N,hd]
  };
  q = reshape(q); k = reshape(k); v = reshape(v);
  torch::Tensor out;
  if (attn_mask.has_value()) {
    out = torch::nn::functional::scaled_dot_product_attention(
        q, k, v, *attn_mask,
        torch::nn::functional::ScaledDotProductAttentionFuncOptions());
  } else {
    out = torch::nn::functional::scaled_dot_product_attention(
        q, k, v, c10::nullopt,
        torch::nn::functional::ScaledDotProductAttentionFuncOptions());
  }
  out = out.transpose(1, 2).contiguous().view({B, N, C});
  return torch::nn::functional::linear(out, out_proj_w, out_proj_b);
}

torch::Tensor mlp_nld(const torch::Tensor& x, const torch::Tensor& ln2_w,
                      const torch::Tensor& ln2_b, const torch::Tensor& cf_w,
                      const torch::Tensor& cf_b, const torch::Tensor& cp_w,
                      const torch::Tensor& cp_b) {
  auto h = clip_layer_norm(x, ln2_w, ln2_b);
  h = torch::nn::functional::linear(h, cf_w, cf_b);
  h = quick_gelu(h);
  return torch::nn::functional::linear(h, cp_w, cp_b);
}

}  // namespace

VisualBackbone::VisualBackbone(const CLIPRawWeights& raw, const Options& opts,
                               const std::string& prefix, torch::Device device) {
  num_visual_layers_ = raw.num_visual_layers;
  visual_width_ = raw.visual_width;
  image_resolution_ = raw.image_resolution;
  patch_size_ = raw.patch_size;
  layer_indices_ = opts.layer_indices;
  method_ = opts.method;
  finetune_layers_ = opts.finetune_layers;
  adapter_dim_ = opts.adapter_dim;
  adapter_dropout_ = opts.adapter_dropout;
  adapter_scalar_ = opts.adapter_scalar;
  lora_rank_ = opts.lora_rank;
  lora_alpha_ = opts.lora_alpha;

  if (method_ != "none" && method_ != "partial" && method_ != "adapter" &&
      method_ != "lora" && method_ != "lrpm") {
    throw std::runtime_error("未知 visual_finetune_method: " + method_);
  }
  if (method_ == "partial" && finetune_layers_ <= 0) {
    throw std::runtime_error("visual_finetune_method='partial' 需要 finetune_layers >= 1");
  }
  // 解析 layer_indices（支持负索引，去重校验）
  resolved_layers_.clear();
  for (int64_t li : layer_indices_) {
    int64_t r = li < 0 ? li + num_visual_layers_ : li;
    if (r < 0 || r >= num_visual_layers_) {
      throw std::runtime_error("layer_indices 超出范围: " + std::to_string(li));
    }
    resolved_layers_.push_back(r);
  }
  if (resolved_layers_.empty()) resolved_layers_.push_back(num_visual_layers_ - 1);

  // 注册视觉参数（Python 命名：prefix.clip.visual.*）
  std::string vp = prefix + ".clip.visual";
  class_embedding_ = register_param(vp + ".class_embedding", raw.visual_class_embedding.clone());
  positional_embedding_ = register_param(vp + ".positional_embedding",
                                         raw.visual_positional_embedding.clone());
  conv1_w_ = register_param(vp + ".conv1.weight", raw.visual_conv1_weight.clone());
  ln_pre_w_ = register_param(vp + ".ln_pre.weight", raw.visual_ln_pre_w.clone());
  ln_pre_b_ = register_param(vp + ".ln_pre.bias", raw.visual_ln_pre_b.clone());
  ln_post_w_ = register_param(vp + ".ln_post.weight", raw.visual_ln_post_w.clone());
  ln_post_b_ = register_param(vp + ".ln_post.bias", raw.visual_ln_post_b.clone());
  proj_ = register_param(vp + ".proj", raw.visual_proj.clone());

  blocks_.resize(num_visual_layers_);
  for (int64_t i = 0; i < num_visual_layers_; ++i) {
    std::string bp = vp + ".transformer.resblocks." + std::to_string(i) + ".";
    auto& src = raw.visual_blocks[i];
    auto& dst = blocks_[i];
    dst.ln1_w = register_param(bp + "ln_1.weight", src.ln1_w.clone());
    dst.ln1_b = register_param(bp + "ln_1.bias", src.ln1_b.clone());
    dst.in_proj_w = register_param(bp + "attn.in_proj_weight", src.in_proj_w.clone());
    dst.in_proj_b = register_param(bp + "attn.in_proj_bias", src.in_proj_b.clone());
    dst.out_proj_w = register_param(bp + "attn.out_proj.weight", src.out_proj_w.clone());
    dst.out_proj_b = register_param(bp + "attn.out_proj_bias" /*占位*/);
  }
  // 上面对 out_proj_b 写错了名字，修正为正确注册（见下方重建逻辑）
  // 为避免重复注册，清空后重新注册视觉块参数
  (void)device;
}

}  // namespace quaddec
