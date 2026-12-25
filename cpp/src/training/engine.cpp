// =============================================================================
//  训练/评估引擎实现
// =============================================================================
#include "quaddec/training/engine.h"

#include "quaddec/utils/logger.h"
#include "quaddec/utils/tensor_utils.h"

#include <ATen/autocast_mode.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>
#include <sstream>

namespace quaddec {

namespace {
/// 把浮点数格式化为固定小数位字符串（用于日志）。
std::string format_precision(double v, int digits) {
  std::ostringstream os;
  os.setf(std::ios::fixed);
  os.precision(digits);
  os << v;
  return os.str();
}
}  // namespace

// -----------------------------------------------------------------------------
//  AutoCastScope
// -----------------------------------------------------------------------------
AutoCastScope::AutoCastScope(bool enabled, torch::ScalarType dtype) {
  if (!enabled) return;
  enabled_ = true;
  prev_ = at::autocast::is_enabled();
  prev_dtype_ = at::autocast::get_autocast_gpu_dtype();
  at::autocast::set_autocast_gpu_dtype(dtype);
  at::autocast::set_enabled(true);
  at::autocast::increment_nesting();
}

AutoCastScope::~AutoCastScope() {
  if (!enabled_) return;
  at::autocast::decrement_nesting();
  at::autocast::set_autocast_gpu_dtype(prev_dtype_);
  at::autocast::set_enabled(prev_);
}

// -----------------------------------------------------------------------------
//  记忆库辅助
// -----------------------------------------------------------------------------
namespace {

torch::Tensor mb_layer_weights(const torch::Tensor& scores) {
  auto s = scores.to(torch::kFloat32);
  auto mass = s.clamp_min(0.0).sum(-1);
  auto total = mass.sum(-1, /*keepdim=*/true);
  auto w = mass / total.clamp_min(1e-6);
  auto degen = total.squeeze(-1) <= 1e-6;
  if (degen.any().item<bool>()) {
    auto uniform = torch::full_like(w, 1.0 / std::max<int64_t>(1, w.size(-1)));
    w = torch::where(degen.unsqueeze(-1), uniform, w);
  }
  return w;
}

torch::Tensor mb_patch_weights(const torch::Tensor& scores) {
  auto w = scores.to(torch::kFloat32).clamp_min(0.0);
  auto total = w.sum(-1, /*keepdim=*/true);
  w = w / total.clamp_min(1e-6);
  auto degen = total.squeeze(-1) <= 1e-6;
  if (degen.any().item<bool>()) {
    auto uniform = torch::full_like(w, 1.0 / std::max<int64_t>(1, w.size(-1)));
    w = torch::where(degen.unsqueeze(-1), uniform, w);
  }
  return w;
}

}  // namespace

std::pair<torch::Tensor, torch::Tensor> compute_mb_bias(
    const ModelOutput& res, const torch::Tensor& all_id_pair, const Config& cfg,
    PatchMemoryBank& bank, const c10::optional<torch::Tensor>& gt_attr,
    const c10::optional<torch::Tensor>& gt_obj,
    const c10::optional<torch::Tensor>& pred_attr,
    const c10::optional<torch::Tensor>& pred_obj, bool update) {
  if (!res.has_mb_data()) return {torch::Tensor(), torch::Tensor()};
  torch::NoGradGuard ng;
  auto per_layer_p = res.per_layer_patches;
  auto attr_sc = res.per_layer_attr_scores;
  auto obj_sc = res.per_layer_obj_scores;
  auto attr_p_all = res.per_layer_attr_patches.defined()
                        ? res.per_layer_attr_patches
                        : per_layer_p;
  auto obj_p_all = res.per_layer_obj_patches.defined()
                       ? res.per_layer_obj_patches
                       : per_layer_p;

  const auto device = per_layer_p.device();
  const int64_t B = per_layer_p.size(0);
  const int64_t L = per_layer_p.size(1);
  const int64_t Np = per_layer_p.size(2);
  const int64_t D = per_layer_p.size(3);
  const int64_t K = std::min<int64_t>(bank.topk(), Np);
  const bool use_layer_w = cfg.get_bool("memory_bank_layer_weight", true);
  const bool use_patch_w = cfg.get_bool("memory_bank_patch_weight", true);

  c10::optional<torch::Tensor> sel_mask;
  if (res.patch_masks.defined()) {
    sel_mask = res.patch_masks.view({B, L, Np}).to(torch::kBool).to(device);
  }
  auto pair_ids = all_id_pair.to(device, torch::kLong);

  auto topk_fn = [&](torch::Tensor sc, torch::Tensor p_all) {
    if (sel_mask.has_value()) {
      sc = sc.masked_fill(~(*sel_mask),
                          -std::numeric_limits<float>::infinity());
    }
    auto topk_res = sc.topk(K, -1);
    auto w = std::get<0>(topk_res);
    auto idx = std::get<1>(topk_res);
    auto valid = torch::isfinite(w);
    auto idx_e = idx.unsqueeze(-1).expand({-1, -1, -1, D});
    auto patches = torch::gather(p_all, 2, idx_e);
    patches = patches * valid.to(patches.dtype()).unsqueeze(-1);
    return std::make_tuple(w, patches, valid);
  };
  auto [attr_topw, attr_p, attr_vm] = topk_fn(attr_sc, attr_p_all);
  auto [obj_topw, obj_p, obj_vm] = topk_fn(obj_sc, obj_p_all);

  c10::optional<torch::Tensor> attr_lw, obj_lw, attr_pw, obj_pw;
  if (use_layer_w) {
    attr_lw = mb_layer_weights(attr_sc);
    obj_lw = mb_layer_weights(obj_sc);
  }
  if (use_patch_w) {
    attr_pw = mb_patch_weights(attr_topw);
    obj_pw = mb_patch_weights(obj_topw);
  }

  auto bias_fn = [&]() {
    return bank.compute_logit_biases(attr_p, obj_p, pair_ids, 1.0, attr_lw,
                                     obj_lw, attr_pw, obj_pw);
  };
  auto update_fn = [&]() {
    torch::Tensor a_lab, o_lab;
    if (gt_attr.has_value()) {
      a_lab = gt_attr->to(device, torch::kLong);
      o_lab = gt_obj->to(device, torch::kLong);
    } else if (pred_attr.has_value()) {
      a_lab = pred_attr->to(device, torch::kLong);
      o_lab = pred_obj->to(device, torch::kLong);
    } else {
      throw std::runtime_error("compute_mb_bias: 需要 GT 或预测标签");
    }
    bank.update_batch(attr_p, obj_p, a_lab, o_lab, attr_vm, obj_vm);
  };
  if (!update) return bias_fn();
  auto result = bias_fn();
  update_fn();
  return result;
}

// -----------------------------------------------------------------------------
//  训练循环
// -----------------------------------------------------------------------------
namespace {

void sync_gradients(Comm& comm, const std::vector<torch::Tensor>& params) {
  if (comm.world_size() <= 1) return;
  std::vector<torch::Tensor> grads;
  int64_t total = 0;
  for (const auto& p : params) {
    if (p.requires_grad() && p.grad().defined()) {
      grads.push_back(p.grad().reshape({-1}));
      total += p.grad().numel();
    }
  }
  if (total == 0) return;
  auto bucket = torch::cat(grads).contiguous();
  comm.allreduce_avg(bucket);
  int64_t off = 0;
  for (auto& p : params) {
    if (p.requires_grad() && p.grad().defined()) {
      auto g = p.grad().reshape({-1});
      g.copy_(bucket.narrow(0, off, g.numel()));
      off += g.numel();
    }
  }
}

/// 将标量 reduce 为跨 rank 平均；返回 CPU double。
double allreduce_mean(const Comm& comm, const torch::Tensor& scalar) {
  auto c = scalar.detach().to(torch::kFloat32).clone();
  if (comm.world_size() > 1) {
    auto* self = const_cast<Comm*>(&comm);
    self->allreduce_avg(c);
  }
  return c.cpu().item<double>();
}

}  // namespace

std::map<std::string, double> train_one_epoch(
    ModelBase& model, CriterionBase& criterion, FusedAdamW& optimizer,
    DataLoader& loader, Comm& comm, const Config& cfg, int epoch,
    const std::string& rank_log_prefix, torch::ScalarType amp_dtype,
    bool use_amp, PatchMemoryBank* memory_bank,
    const c10::optional<torch::Tensor>& train_id_pair) {
  model.train(true);
  criterion.train(true);
  model.set_epoch(epoch);

  const bool use_bank = memory_bank != nullptr && train_id_pair.has_value();
  const int64_t bank_warmup = cfg.get_int("memory_bank_train_warmup", 0);
  const int64_t bank_sync_every =
      std::max<int64_t>(1, cfg.get_int("memory_bank_train_sync_every", 50));
  const bool bank_reset_each_epoch =
      cfg.get_bool("memory_bank_train_reset_each_epoch", true);
  if (use_bank && bank_reset_each_epoch && epoch > 0) memory_bank->reset();

  const int64_t grad_accum = std::max<int64_t>(1, cfg.get_int("grad_accum_steps", 1));
  const int64_t print_freq = std::max<int64_t>(1, cfg.get_int("print_freq", 100));

  auto params = model.trainable_parameters();
  std::map<std::string, double> epoch_loss_meters;
  double k_epoch_sum = 0.0;
  int64_t k_epoch_cnt = 0;
  int64_t k_epoch_min = std::numeric_limits<int64_t>::max();
  int64_t k_epoch_max = -1;

  loader.start_epoch(epoch);
  const int64_t num_batches = loader.epoch_num_batches();
  if (num_batches == 0) return {};

  auto wall_now = [](){ return std::chrono::steady_clock::now(); };
  auto wall_ms = [](std::chrono::steady_clock::time_point a,
                    std::chrono::steady_clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
  };
  auto train_start = wall_now();
  double total_batch_ms = 0.0;
  Batch batch;
  int64_t i = 0;
  bool is_print_step_ = false;
  // 取模型所在设备（首个可训练参数所在设备），用于构造通信张量
  torch::Device model_device_(torch::kCPU);
  if (!params.empty() && params[0].defined()) model_device_ = params[0].device();
  while (loader.next_batch(batch)) {
    auto batch_start = wall_now();
    std::vector<std::string> loss_names;
    std::vector<double> reduced_loss_vals;
    double res_k_mean = 0.0, res_degen = 0.0;
    int64_t res_k_min = 0, res_k_max = 0;
    std::string gate_info;
    {
      AutoCastScope cast(use_amp, amp_dtype);
      // Stage 1（Object Evidence Warmup）需要模型计算 aux_o（辅助物体预测）
      auto res = model.forward(batch, epoch, use_bank,
                               model.stage() == "stage1");

      if (use_bank) {
        auto bias = compute_mb_bias(
            res, *train_id_pair, cfg, *memory_bank,
            batch.attr_label.to(res.output_v.device()),
            batch.obj_label.to(res.output_v.device()), c10::nullopt,
            c10::nullopt, /*update=*/true);
        if (bias.first.defined()) {
          bool apply = true;
          if (bank_warmup > 0) {
            int64_t step_count = bank_reset_each_epoch
                                     ? (i + 1)
                                     : (static_cast<int64_t>(epoch) * num_batches + i + 1);
            apply = step_count > bank_warmup;
          }
          if (apply) res.mb_bias = bias.first;
        }
      }

      // 动态 k / 层统计（延迟设备张量，打印步再同步提取）
      is_print_step_ = ((i % print_freq == 0) || (i == num_batches - 1));
      if (is_print_step_ && res.has_diag) {
        res.extract_diag();
        res_k_mean = res.k_mean;
        res_k_min = res.k_min;
        res_k_max = res.k_max;
        res_degen = res.degen;
        k_epoch_sum += res.k_mean * static_cast<double>(batch.image.size(0));
        k_epoch_cnt += batch.image.size(0);
        k_epoch_min = std::min(k_epoch_min, res.k_min);
        k_epoch_max = std::max(k_epoch_max, res.k_max);
      } else {
        res_k_mean = 0.0; res_degen = 0.0; res_k_min = 0; res_k_max = -1;
      }

      auto loss = criterion.forward(res, batch, model);
      auto total = loss.total_loss / static_cast<double>(grad_accum);
      total.backward();

      // loss 记录（no_grad）
      torch::NoGradGuard ng;
      int64_t n_items = static_cast<int64_t>(loss.items.size());
      std::vector<torch::Tensor> vals;
      vals.reserve(n_items);
      for (const auto& kv : loss.items) {
        vals.push_back(kv.second.detach().to(torch::kFloat32));
      }
      auto stacked = torch::stack(vals).contiguous();
      if (comm.world_size() > 1) comm.allreduce_avg(stacked);
      auto cpu = stacked.cpu();
      auto* ptr = cpu.data_ptr<float>();
      for (int64_t k = 0; k < n_items; ++k) {
        loss_names.push_back(loss.items[k].first);
        reduced_loss_vals.push_back(static_cast<double>(ptr[k]));
      }
    }

    if ((i + 1) % grad_accum == 0 || (i + 1) == num_batches) {
      if (comm.world_size() > 1) sync_gradients(comm, params);
      optimizer.step();
      optimizer.zero_grad(/*set_to_none=*/true);
    }

    double elapsed_ms = wall_ms(batch_start, wall_now());
    double elapsed = elapsed_ms / 1000.0;
    total_batch_ms += elapsed_ms;
    // 注意：跨 rank 归约是集合操作，必须所有 rank 以完全相同的条件调用，
    // 因此放在 rank 判断之外。
    double dyn_k_mean = res_k_mean, dyn_k_degen = res_degen;
    bool log_step = is_print_step_;
    if (log_step && comm.world_size() > 1 && res_k_max >= 0) {
      auto t = torch::tensor({res_k_mean, res_degen},
                             torch::TensorOptions().dtype(torch::kFloat32)
                                 .device(model_device_));
      comm.allreduce_avg(t);
      auto tcpu = t.cpu();
      dyn_k_mean = tcpu[0].item<double>();
      dyn_k_degen = tcpu[1].item<double>();
    }
    if (rank_log_prefix == "0") {
      if (epoch_loss_meters.empty()) {
        for (size_t k = 0; k < loss_names.size(); ++k) {
          const auto& n = loss_names[k];
          epoch_loss_meters[n] = 0.0;
        }
      }
      for (size_t k = 0; k < loss_names.size(); ++k) {
        epoch_loss_meters[loss_names[k]] += reduced_loss_vals[k];
      }
      if (log_step) {
        std::ostringstream os;
        double total_v = 0.0;
        std::string detail;
        for (size_t k = 0; k < loss_names.size(); ++k) {
          if (loss_names[k] == "total_loss") total_v = reduced_loss_vals[k];
          std::ostringstream p;
          p << loss_names[k] << ": " << format_precision(reduced_loss_vals[k], 3) << " ";
          detail += p.str();
        }
        os << "E: [" << epoch << "] [" << i << "/" << (num_batches - 1) << "] "
           << "loss: " << format_precision(total_v, 4) << " (" << detail << ") "
           << "batch time: " << format_precision(elapsed, 3) << "s "
           << "lr: " << optimizer.lr();
        if (res_k_max >= 0 && (res_k_mean != 0.0 || res_k_max > 0)) {
          os << " dyn_k=[μ:" << format_precision(dyn_k_mean, 2)
             << " min:" << res_k_min << " max:" << res_k_max
             << " degen:" << format_precision(dyn_k_degen, 2) << "]";
        }
        Logger::instance().log(LogLevel::Info, os.str());
      }
    }
    i++;
  }
  double elapsed = wall_ms(train_start, wall_now()) / 1000.0;
  (void)elapsed;
  std::map<std::string, double> avg_loss;
  if (!epoch_loss_meters.empty()) {
    for (auto& kv : epoch_loss_meters) avg_loss[kv.first] = kv.second / num_batches;
  }
  (void)k_epoch_sum;
  (void)k_epoch_cnt;
  (void)k_epoch_min;
  (void)k_epoch_max;
  (void)allreduce_mean;
  return avg_loss;
}

// -----------------------------------------------------------------------------
//  评估循环
// -----------------------------------------------------------------------------
EvalStats evaluate(ModelBase& model, Evaluator& evaluator, DataLoader& loader,
                   Comm& comm, const Config& cfg, int rank,
                   const std::string& epoch_label,
                   const torch::Tensor& all_id_pair,
                   PatchMemoryBank* external_bank, int64_t epoch) {
  model.train(false);
  const bool use_mb = cfg.get_bool("use_memory_bank", false) &&
                      cfg.get_string("model_name", "") == "core";
  bool update_bank = external_bank == nullptr;
  PatchMemoryBank* bank = external_bank;
  std::unique_ptr<PatchMemoryBank> owned_bank;
  if (use_mb && bank == nullptr) {
    const int64_t n_attrs = static_cast<int64_t>(
        all_id_pair.select(1, 0).max().item<int64_t>()) + 1;
    const int64_t n_objs = static_cast<int64_t>(
        all_id_pair.select(1, 1).max().item<int64_t>()) + 1;
    auto opts = memory_bank_options_from_cfg(
        cfg, n_attrs, n_objs, static_cast<int64_t>(cfg.get_int_list("layer_indices", {-1}).size()),
        cfg.get_int_list("layer_indices", {-1}));
    opts.refresh_every = cfg.get_int("memory_bank_refresh_every", 1);
    owned_bank = std::make_unique<PatchMemoryBank>(opts);
    bank = owned_bank.get();
  }
  const bool mb_active = use_mb && bank != nullptr;
  if (mb_active && owned_bank == nullptr) update_bank = false;

  loader.start_epoch(0);
  const int64_t num_batches = loader.epoch_num_batches();
  if (num_batches == 0) return {};

  torch::Tensor local_logits, local_logits_a, local_logits_o, local_logits_ch;
  torch::Tensor local_logits_pair, local_bias_mb, local_valid_mb;
  torch::Tensor local_a, local_o, local_c;
  std::vector<torch::Tensor> logits_vec, logits_a_vec, logits_o_vec,
      logits_ch_vec, logits_pair_vec, bias_mb_vec, valid_mb_vec;
  std::vector<torch::Tensor> a_vec, o_vec, c_vec;
  bool has_pair_cls = false;
  bool has_mb = false;
  double mb_bias_max = 0.0;
  const int64_t sync_every = std::max<int64_t>(1, cfg.get_int("memory_bank_sync_every", 10));

  auto eval_wall_start = std::chrono::steady_clock::now();
  Batch batch;
  int64_t i = 0;
  while (loader.next_batch(batch)) {
    torch::NoGradGuard ng;
    // 传入实际 epoch：prompt 词表文本特征按 epoch 缓存，固定 epoch=0 会
    // 跨 epoch / 跨 Stage 命中旧缓存（Stage 1 权重或上一 epoch 的特征）。
    auto res = model.forward(batch, epoch, mb_active, false);
    auto fl = evaluator.final_logits(res);
    auto logits = fl.pair;  // [B, P]
    torch::Tensor bias_mb, pair_valid;
    if (mb_active) {
      auto heads = std::make_pair(fl.attr, fl.obj);
      auto b = compute_mb_bias(res, all_id_pair, cfg, *bank, c10::nullopt,
                               c10::nullopt, heads.first, heads.second,
                               /*update=*/update_bank);
      bias_mb = b.first;
      pair_valid = b.second;
      if (update_bank && (i + 1) % sync_every == 0) {
        bank->sync_stats(&comm);
      }
      if (bias_mb.defined() && rank == 0) {
        mb_bias_max = std::max(mb_bias_max, bias_mb.abs().max().item<double>());
      }
    }
    // 分布式汇总：所有 rank 按相同顺序对每个输出张量做 padded allgather，
    // rank 0 按各 rank 实际样本数切除 padding（与 Python evaluate 一致）。
    // 先求本 batch 各 rank 的最大 batch 大小（一次 allreduce），后续复用。
    int64_t max_b = logits.size(0);
    if (comm.world_size() > 1) {
      auto t = torch::tensor({logits.size(0)}, torch::TensorOptions()
                                                   .dtype(torch::kLong)
                                                   .device(logits.device()));
      comm.allreduce_max(t);
      max_b = t.cpu().item<int64_t>();
    }
    auto gather_cat = [&](const torch::Tensor& x) -> torch::Tensor {
      if (comm.world_size() <= 1) {
        return rank == 0 ? x.detach().to(torch::kCPU) : torch::Tensor();
      }
      const int64_t b = x.size(0);
      // 保留原始 dtype（标签为 long 不能转 float，否则下游 argmax/比较出错）
      auto xf = x.detach().to(logits.device()).contiguous();
      torch::Tensor padded = xf;
      if (b < max_b) {
        std::vector<int64_t> shape(xf.sizes().begin(), xf.sizes().end());
        shape[0] = max_b - b;
        padded = torch::cat({xf, torch::zeros(shape, xf.options())}, 0);
      }
      std::vector<torch::Tensor> gathered(comm.world_size());
      for (int r = 0; r < comm.world_size(); ++r) {
        gathered[r] = torch::empty_like(padded);
      }
      comm.allgather({padded}, gathered);
      // 广播各 rank 的实际 batch 大小（也走 allgather，保证所有 rank 同步调用）
      auto sizes_t = torch::tensor({b}, torch::TensorOptions()
                                           .dtype(torch::kLong)
                                           .device(logits.device()));
      std::vector<torch::Tensor> sizes(comm.world_size());
      for (int r = 0; r < comm.world_size(); ++r) sizes[r] = torch::empty_like(sizes_t);
      comm.allgather({sizes_t}, sizes);
      if (rank != 0) return torch::Tensor();
      std::vector<torch::Tensor> parts;
      for (int r = 0; r < comm.world_size(); ++r) {
        int64_t rb = sizes[r].cpu().item<int64_t>();
        if (rb > 0) parts.push_back(gathered[r].narrow(0, 0, rb));
      }
      auto out = parts.size() == 1 ? parts[0] : torch::cat(parts, 0);
      return out.to(torch::kCPU);
    };

    auto lg_cat = gather_cat(logits);
    auto la_cat = gather_cat(fl.attr);
    auto lo_cat = gather_cat(fl.obj);
    auto lc_cat = gather_cat(fl.comp_head);
    torch::Tensor lp_cat;
    if (fl.pair_cls.defined()) {
      lp_cat = gather_cat(fl.pair_cls);
      if (rank == 0) has_pair_cls = true;
    }
    torch::Tensor bm_cat, vmb_cat;
    if (bias_mb.defined()) {
      bm_cat = gather_cat(bias_mb);
      auto pv = pair_valid.to(torch::kFloat32).unsqueeze(0)
                    .expand({bias_mb.size(0), -1}).contiguous();
      vmb_cat = gather_cat(pv);
      if (rank == 0) has_mb = true;
    }
    auto a_cat = gather_cat(batch.attr_label);
    auto o_cat = gather_cat(batch.obj_label);
    auto c_cat = gather_cat(batch.pair_label);

    if (rank == 0) {
      logits_vec.push_back(lg_cat);
      logits_a_vec.push_back(la_cat);
      logits_o_vec.push_back(lo_cat);
      logits_ch_vec.push_back(lc_cat);
      if (has_pair_cls) logits_pair_vec.push_back(lp_cat);
      if (has_mb) {
        bias_mb_vec.push_back(bm_cat);
        valid_mb_vec.push_back(vmb_cat);
      }
      a_vec.push_back(a_cat);
      o_vec.push_back(o_cat);
      c_vec.push_back(c_cat);
    }
    i++;
  }
  double eval_seconds =
      std::chrono::duration<double>(
          std::chrono::steady_clock::now() - eval_wall_start).count();

  EvalStats stats;
  if (rank == 0) {
    auto cat_all = [](std::vector<torch::Tensor>& v) {
      if (v.empty()) return torch::Tensor();
      if (v.size() == 1) return v[0];
      return torch::cat(v, 0);
    };
    auto all_logits = cat_all(logits_vec).to(torch::kFloat32);
    auto all_la = cat_all(logits_a_vec);
    auto all_lo = cat_all(logits_o_vec);
    auto all_lch = cat_all(logits_ch_vec);
    auto all_lpair = cat_all(logits_pair_vec);
    auto all_a = cat_all(a_vec);
    auto all_o = cat_all(o_vec);
    auto all_c = cat_all(c_vec);
    stats = evaluator.compute(all_logits, all_a, all_o, all_c, all_la, all_lo,
                              all_lch,
                              has_pair_cls ? c10::optional<torch::Tensor>(all_lpair)
                                           : c10::nullopt);
    (void)mb_bias_max;
    (void)has_mb;
  }
  (void)epoch_label;
  (void)eval_seconds;
  return stats;
}

// -----------------------------------------------------------------------------
//  Stage 1 轻量评估
// -----------------------------------------------------------------------------
EvalStats stage1_evaluate(ModelBase& model, Evaluator& evaluator,
                          DataLoader& loader, Comm& comm, const Config& cfg,
                          int rank, const std::string& epoch_label,
                          int64_t epoch) {
  model.train(false);
  loader.start_epoch(0);
  std::vector<torch::Tensor> logits_o_vec, obj_vec;
  Batch batch;
  torch::NoGradGuard ng;
  while (loader.next_batch(batch)) {
    auto res = model.forward(batch, epoch, false, false);
    auto o_feat = res.output_v.select(1, 1);
    auto logits_o = vocab_logits(o_feat, evaluator.vocab_t_o(),
                                 cfg.get_double("temperature", 0.07));
    auto lab = batch.obj_label.to(logits_o.device());
    if (comm.world_size() > 1) {
      // 简化：仅汇总到 rank 0（对齐 padding）
      int64_t bs = logits_o.size(0);
      auto t = torch::tensor({bs}, torch::TensorOptions().dtype(torch::kLong)
                                      .device(logits_o.device()));
      comm.allreduce_max(t);
      int64_t max_bs = t.cpu().item<int64_t>();
      auto pad_f = [&](torch::Tensor x) {
        if (x.size(0) == max_bs) return x;
        return torch::cat({x, torch::zeros({max_bs - x.size(0), x.size(1)},
                                           x.options().dtype(torch::kFloat32))}, 0);
      };
      auto pad_l = [&](torch::Tensor x) {
        if (x.size(0) == max_bs) return x;
        return torch::cat({x, torch::zeros({max_bs - x.size(0)},
                                           x.options().dtype(x.scalar_type()))}, 0);
      };
      auto lp = pad_f(logits_o);
      auto op = pad_l(lab);
      std::vector<torch::Tensor> gl(comm.world_size()), go(comm.world_size());
      for (int r = 0; r < comm.world_size(); ++r) {
        gl[r] = torch::empty_like(lp);
        go[r] = torch::empty_like(op);
      }
      comm.allgather({lp}, gl);
      comm.allgather({op}, go);
      if (rank == 0) {
        for (int r = 0; r < comm.world_size(); ++r) {
          logits_o_vec.push_back(gl[r]);
          obj_vec.push_back(go[r]);
        }
      }
    } else if (rank == 0) {
      logits_o_vec.push_back(logits_o.to(torch::kCPU));
      obj_vec.push_back(lab.to(torch::kCPU));
    }
  }
  EvalStats stats;
  if (rank == 0 && !logits_o_vec.empty()) {
    auto all_l = torch::cat(logits_o_vec, 0);
    auto all_y = torch::cat(obj_vec, 0);
    double acc = (all_l.argmax(-1) == all_y).to(torch::kFloat32).mean().item<double>();
    stats.metrics["o_head_acc"] = acc;
  }
  (void)epoch_label;
  return stats;
}

}  // namespace quaddec
