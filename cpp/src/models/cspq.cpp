// =============================================================================
//  CSPQ 模型实现
// =============================================================================
#include "quaddec/models/cspq.h"

#include <cmath>
#include <stdexcept>

namespace quaddec {

CSPQ::CSPQ(const Config& cfg) {
  const std::string arch = cfg.get_string("clip_arch", "ViT-L/14");
  dim_ = cfg.get_int("dim", arch == "ViT-B/32" ? 512 : 768);
  n_heads_ = cfg.get_int("n_heads", 12);
  dropout_ = cfg.get_double("dropout", 0.1);
  num_types_ = cfg.get_int("num_attr_types", 6);
  queries_per_type_ = cfg.get_int("queries_per_type", 2);
  sel_ratio_ = cfg.get_double("sparse_patch_ratio", 1.0);
  sel_tau_ = cfg.get_double("sparse_patch_temperature", 1.0);
  head_dropout_ = cfg.get_double("head_dropout", 0.2);

  CLIP2::Options bopts;
  bopts.clip_arch = arch;
  bopts.clip_weight_path = cfg.get_string("clip_weight_path", "");
  bopts.layer_indices = cfg.get_int_list("layer_indices", {-1});
  bopts.visual_finetune_method = cfg.get_string("visual_finetune_method", "none");
  bopts.text_finetune_method = cfg.get_string("text_finetune_method", "none");
  bopts.finetune_layers = cfg.get_int("finetune_layers", 0);
  bopts.adapter_dim = cfg.get_int("adapter_dim", 64);
  bopts.adapter_dropout = cfg.get_double("adapter_dropout", 0.1);
  bopts.adapter_scalar = cfg.get_double("adapter_scalar", 1.0);
  bopts.lora_rank = cfg.get_int("lora_rank", 8);
  bopts.lora_alpha = cfg.get_double("lora_alpha", 16.0);
  bopts.vocab_text_chunk_size = cfg.get_int("vocab_text_chunk_size", 1024);
  bopts.use_prompt_amp = cfg.get_bool("use_prompt_amp", false);
  bopts.prompt_amp_dtype = cfg.get_string("prompt_amp_dtype", "float16");
  bopts.attr_dropout = cfg.get_double("attr_dropout", 0.0);
  backbone_ = std::make_unique<CLIP2>(bopts, "backbone", torch::kCPU);
  add_submodule(*backbone_, "");

  auto opts = torch::TensorOptions().dtype(torch::kFloat32);
  o_query_ = register_param("o_query", torch::randn({1, 1, dim_}, opts) * 0.02);
  type_queries_ = register_param(
      "type_queries", torch::randn({num_types_, queries_per_type_, dim_}, opts) * 0.02);

  cross_attn_o_ = std::make_unique<MultiHeadAttention>(dim_, n_heads_, dropout_, "cross_attn_o");
  cross_attn_a_ = std::make_unique<MultiHeadAttention>(dim_, n_heads_, dropout_, "cross_attn_a");
  add_submodule(*cross_attn_o_, "");
  add_submodule(*cross_attn_a_, "");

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
  sel_q_w_ = register_param("selector.q_proj.weight", init_w(dim_, dim_));
  sel_q_b_ = register_param("selector.q_proj.bias", init_b(dim_));
  sel_k_w_ = register_param("selector.k_proj.weight", init_w(dim_, dim_));
  sel_k_b_ = register_param("selector.k_proj.bias", init_b(dim_));

  router0_w_ = register_param("router.0.weight", init_w(dim_, dim_ * 2));
  router0_b_ = register_param("router.0.bias", init_b(dim_));
  router2_w_ = register_param("router.2.weight", init_w(num_types_, dim_));
  router2_b_ = register_param("router.2.bias", init_b(num_types_));

  auto build_head = [&](const std::string& prefix,
                        torch::Tensor& l1w, torch::Tensor& l1b,
                        torch::Tensor& l2w, torch::Tensor& l2b,
                        torch::Tensor& bw, torch::Tensor& bb,
                        torch::Tensor& brm, torch::Tensor& brv) {
    int64_t hidden = dim_ * cfg.get_int("head_hidden_mult", 2);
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

  int64_t c_hidden = dim_ * cfg.get_int("c_head_hidden_mult", 1);
  c_lin0_w_ = register_param("c_head.0.weight", init_w(c_hidden, dim_ * 2));
  c_lin0_b_ = register_param("c_head.0.bias", init_b(c_hidden));
  c_ln1_w_ = register_param("c_head.1.weight", torch::ones({c_hidden}, opts));
  c_ln1_b_ = register_param("c_head.1.bias", torch::zeros({c_hidden}, opts));
  c_lin3_w_ = register_param("c_head.3.weight", init_w(dim_, c_hidden));
  c_lin3_b_ = register_param("c_head.3.bias", init_b(dim_));
}

void CSPQ::bind_vocab(const Vocab& vocab, const SimpleTokenizer& tokenizer) {
  backbone_->set_text_vocab(vocab.attr.id2str, vocab.obj.id2str,
                            vocab.all_id_pair, vocab.train_id_pair, tokenizer);
  resync_from_children();
}

ModelOutput CSPQ::forward(const Batch& batch, int64_t epoch,
                          bool return_mb_data, bool stage1) {
  (void)return_mb_data;
  (void)stage1;
  const auto device = o_query_.device();
  auto image = batch.image.to(device);
  auto vis = backbone_->encode_image(image, false);
  auto img_cls = vis.img_cls;
  auto patches = vis.patch_feats;  // [B, N, C]
  const int64_t B = patches.size(0);

  // 1) 对象 query 交叉注意力
  auto o_q = o_query_.expand({B, -1, -1});
  auto [x_o_out, attn_o] = cross_attn_o_->forward(o_q, patches, patches);
  (void)attn_o;
  auto x_o = x_o_out.squeeze(1);  // [B, C]

  // 2) router
  auto r0 = torch::nn::functional::linear(torch::cat({img_cls, x_o}, -1),
                                          router0_w_, router0_b_);
  r0 = torch::gelu(r0);
  auto type_logits = torch::nn::functional::linear(r0, router2_w_, router2_b_);
  auto type_w = torch::softmax(type_logits, -1);  // [B, num_types]
  // queries = einsum("bk,kqd->bqd", type_w, type_queries) + x_o.unsqueeze(1)
  auto tq = type_queries_.view({num_types_, queries_per_type_ * dim_});
  auto queried = torch::matmul(type_w, tq).view({B, queries_per_type_, dim_});
  auto queries = queried + x_o.unsqueeze(1);

  // 3) SparsePatchSelector（STE top-k）
  const int64_t N = patches.size(1);
  const int64_t D = patches.size(2);
  const int64_t k = std::max<int64_t>(
      1, std::min<int64_t>(N, static_cast<int64_t>(std::ceil(N * sel_ratio_))));
  auto Q = torch::nn::functional::linear(x_o, sel_q_w_, sel_q_b_);
  auto Kp = torch::nn::functional::linear(patches, sel_k_w_, sel_k_b_);
  auto sel_scores = (Q.unsqueeze(1) * Kp).sum(-1) / std::sqrt(static_cast<double>(D));

  torch::Tensor selected, mask, soft_weights;
  if (k == N) {
    mask = torch::ones({B, N}, torch::TensorOptions().dtype(torch::kBool).device(device));
    soft_weights = torch::softmax(sel_scores / sel_tau_, -1);
    selected = patches;
  } else {
    auto topk = sel_scores.topk(k, -1);
    auto indices = std::get<1>(topk);
    mask = torch::zeros({B, N}, torch::TensorOptions().dtype(torch::kBool).device(device));
    mask.scatter_(1, indices, true);
    auto idx_exp = indices.unsqueeze(-1).expand({-1, -1, D});
    auto hard_sel = torch::gather(patches, 1, idx_exp);
    soft_weights = torch::nn::functional::gumbel_softmax(
        sel_scores, torch::nn::functional::GumbelSoftmaxFuncOptions()
                        .tau(sel_tau_).hard(false).dim(-1));
    auto gathered = torch::gather(soft_weights, 1, indices);
    selected = hard_sel + gathered.unsqueeze(-1) * hard_sel.detach() -
               gathered.detach().unsqueeze(-1) * hard_sel.detach();
  }

  // 4) 属性交叉注意力
  auto [x_a_out, attn_a] = cross_attn_a_->forward(queries, selected, selected);
  (void)attn_a;
  auto x_a = x_a_out.mean(1);  // [B, C]

  // 5) heads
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
  auto a = run_head(x_a, a_lin1_w_, a_lin1_b_, a_lin2_w_, a_lin2_b_,
                    a_bn_w_, a_bn_b_, a_bn_rm_, a_bn_rv_);
  auto o = run_head(x_o, o_lin1_w_, o_lin1_b_, o_lin2_w_, o_lin2_b_,
                    o_bn_w_, o_bn_b_, o_bn_rm_, o_bn_rv_);
  auto c_in = torch::cat({a, o}, -1);
  auto h = torch::nn::functional::linear(c_in, c_lin0_w_, c_lin0_b_);
  h = torch::layer_norm(h, {h.size(-1)}, c_ln1_w_, c_ln1_b_, 1e-5);
  h = torch::gelu(h);
  auto epsilon = torch::nn::functional::linear(h, c_lin3_w_, c_lin3_b_);

  ModelOutput out;
  out.output_v = torch::stack({a, o, epsilon}, 1);
  out.type_logits = type_logits.unsqueeze(1);
  out.patch_masks = mask.unsqueeze(1);
  out.img_cls = img_cls;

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
