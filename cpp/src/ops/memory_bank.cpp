// =============================================================================
//  Patch 记忆库实现
// =============================================================================
#include "quaddec/ops/memory_bank.h"

#include "quaddec/distributed/process_group.h"
#include "quaddec/utils/config.h"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>

namespace quaddec {

namespace {

std::vector<std::string> gkeys_from_cov_mode(const std::string& cov_mode) {
  if (cov_mode != "branch" && cov_mode != "shared") {
    throw std::runtime_error("memory bank: cov_mode 必须是 'branch' 或 'shared'");
  }
  return cov_mode == "branch" ? std::vector<std::string>{"attr", "obj"}
                              : std::vector<std::string>{"shared"};
}

}  // namespace

PatchMemoryBank::PatchMemoryBank(Options opts) : opts_(std::move(opts)) {
  if (opts_.dim <= 0 || opts_.n_layers <= 0) {
    throw std::runtime_error("memory bank: dim / n_layers 必须为正");
  }
  if (opts_.refresh_every < 1) opts_.refresh_every = 1;
  gkeys_ = gkeys_from_cov_mode(opts_.cov_mode);
  reset();
}

void PatchMemoryBank::reset() {
  built_ = false;
  n_updates_ = 0;
  dirty_ = false;
  has_synced_ = false;
  synced_.clear();
  device_set_ = false;
  const int64_t L = opts_.n_layers;
  const int64_t D = opts_.dim;
  for (const auto& k : gkeys_) {
    g_N_[k].assign(L, torch::zeros({}));
    g_sum_[k].assign(L, torch::zeros({D}));
    g_sum_sq_[k].assign(L, torch::zeros({D, D}));
  }
  class_N_.assign(L, {});
  class_sum_.assign(L, {});
  for (int64_t l = 0; l < L; ++l) {
    class_N_[l]["attr"] = torch::zeros({opts_.n_attrs});
    class_N_[l]["obj"] = torch::zeros({opts_.n_objs});
    class_sum_[l]["attr"] = torch::zeros({opts_.n_attrs, D});
    class_sum_[l]["obj"] = torch::zeros({opts_.n_objs, D});
  }
  whiten_.clear();
  for (const auto& k : gkeys_) whiten_[k].clear();
}

void PatchMemoryBank::ensure_device(const torch::Device& device) {
  if (device_set_ && device_ == device) return;
  auto move = [&](torch::Tensor& t) { t = t.to(device); };
  for (const auto& k : gkeys_) {
    for (int64_t l = 0; l < opts_.n_layers; ++l) {
      move(g_N_[k][l]);
      move(g_sum_[k][l]);
      move(g_sum_sq_[k][l]);
    }
  }
  for (int64_t l = 0; l < opts_.n_layers; ++l) {
    for (const auto& bk : {"attr", "obj"}) {
      move(class_N_[l][bk]);
      move(class_sum_[l][bk]);
    }
  }
  for (auto& [wk, per_layer] : whiten_) {
    for (auto& [l, entry] : per_layer) {
      for (auto& [bk, we] : entry.banks) {
        move(we.M);
        move(we.q);
        move(we.valid);
      }
    }
  }
  if (has_synced_) {
    for (auto& kv : synced_) move(kv.second);
  }
  device_ = device;
  device_set_ = true;
}

torch::Tensor PatchMemoryBank::prep(const torch::Tensor& x) const {
  auto y = x.detach().to(torch::kFloat32);
  if (opts_.l2norm) {
    auto norm = y.norm(2, -1, /*keepdim=*/true);
    y = torch::where(norm > 1e-12, y / norm.clamp_min(1e-12), torch::zeros_like(y));
  }
  return y;
}

void PatchMemoryBank::accum_global(const std::string& key, int64_t l,
                                   const torch::Tensor& x,
                                   const c10::optional<torch::Tensor>& valid) {
  auto rows = x.reshape({-1, opts_.dim});
  if (valid.has_value()) {
    auto flat_mask = valid->reshape({-1}).to(torch::kBool);
    if (!flat_mask.any().item<bool>()) return;
    rows = rows.index_select(0, torch::nonzero(flat_mask).reshape({-1}));
  }
  if (rows.size(0) == 0) return;
  torch::NoGradGuard no_grad;
  g_N_[key][l] += static_cast<double>(rows.size(0));
  g_sum_[key][l] += rows.sum(0);
  g_sum_sq_[key][l] += torch::matmul(rows.t(), rows);
}

void PatchMemoryBank::update_batch(
    const torch::Tensor& attr_patches, const torch::Tensor& obj_patches,
    const torch::Tensor& attr_labels, const torch::Tensor& obj_labels,
    const c10::optional<torch::Tensor>& attr_mask,
    const c10::optional<torch::Tensor>& obj_mask) {
  TORCH_CHECK(attr_patches.dim() == 4, "attr_patches 需要 [B,L,K,D]");
  const int64_t B = attr_patches.size(0);
  const int64_t L = attr_patches.size(1);
  const int64_t K = attr_patches.size(2);
  const int64_t D = attr_patches.size(3);
  if (D != opts_.dim) {
    throw std::runtime_error("memory bank: patch dim 与 bank dim 不匹配");
  }
  if (obj_patches.sizes() != attr_patches.sizes()) {
    throw std::runtime_error("memory bank: attr_patches 与 obj_patches 形状必须相同");
  }
  const auto device = attr_patches.device();
  ensure_device(device);

  torch::NoGradGuard no_grad;
  auto a = prep(attr_patches);
  auto o = prep(obj_patches);
  auto aid = attr_labels.to(device, torch::kLong);
  auto oid = obj_labels.to(device, torch::kLong);

  torch::Tensor a_cnt, o_cnt;
  if (attr_mask.has_value()) {
    auto m = attr_mask->to(a.dtype());
    a = a * m.unsqueeze(-1);
    a_cnt = m.sum(2);  // [B, L]
  } else {
    a_cnt = torch::full({B, L}, static_cast<double>(K), a.options());
  }
  if (obj_mask.has_value()) {
    auto m = obj_mask->to(o.dtype());
    o = o * m.unsqueeze(-1);
    o_cnt = m.sum(2);
  } else {
    o_cnt = torch::full({B, L}, static_cast<double>(K), o.options());
  }
  auto a_sum = a.sum(2);  // [B, L, D]
  auto o_sum = o.sum(2);

  const int64_t L_use = std::min(L, opts_.n_layers);
  for (int64_t l = 0; l < L_use; ++l) {
    class_sum_[l]["attr"].index_add_(0, aid, a_sum.select(1, l));
    class_N_[l]["attr"].index_add_(0, aid, a_cnt.select(1, l));
    class_sum_[l]["obj"].index_add_(0, oid, o_sum.select(1, l));
    class_N_[l]["obj"].index_add_(0, oid, o_cnt.select(1, l));

    auto am = a.select(1, l);  // [B,K,D]
    auto om = o.select(1, l);
    c10::optional<torch::Tensor> av, ov;
    if (attr_mask.has_value()) av = attr_mask->select(1, l);
    if (obj_mask.has_value()) ov = obj_mask->select(1, l);
    if (opts_.cov_mode == "branch") {
      accum_global("attr", l, am, av);
      accum_global("obj", l, om, ov);
    } else {
      auto merged = torch::cat({am, om}, 1);
      c10::optional<torch::Tensor> merged_v;
      if (av.has_value() || ov.has_value()) {
        auto ones_o = torch::ones_like(om.select(2, 0), torch::kBool);
        auto ones_a = torch::ones_like(am.select(2, 0), torch::kBool);
        merged_v = torch::cat({av.has_value() ? *av : ones_a,
                               ov.has_value() ? *ov : ones_o}, 1);
      }
      accum_global("shared", l, merged, merged_v);
    }
  }
  n_updates_ += 1;
  built_ = true;
  dirty_ = true;
  if (n_updates_ == 1 || n_updates_ % opts_.refresh_every == 0) {
    refresh();
  }
}

void PatchMemoryBank::refresh() {
  if (!dirty_) return;
  torch::NoGradGuard no_grad;
  const int64_t D = opts_.dim;
  for (const auto& wkey : gkeys_) {
    for (int64_t l = 0; l < opts_.n_layers; ++l) {
      double N = g_N_[wkey][l].item<double>();
      if (N < 2.0) {
        whiten_[wkey].erase(l);
        continue;
      }
      auto mu_g = g_sum_[wkey][l] / N;
      auto cov = (g_sum_sq_[wkey][l] - N * torch::outer(mu_g, mu_g)) / (N - 1.0);
      cov = 0.5 * (cov + cov.t());

      auto avg_var = cov.diagonal().mean().clamp_min(0.0);
      auto ridge = opts_.epsilon * avg_var;
      if (!torch::isfinite(ridge).item<bool>() || ridge.item<double>() <= 0.0) {
        ridge = cov.diagonal().mean().clamp_min(1e-6) * 1e-3;
      }
      auto eye = torch::eye(D, cov.options());
      auto cov_r = cov + ridge * eye;

      // 求逆：优先 Cholesky（数值稳定、速度比 eigh 快 ~10x）；
      // 高条件数/非正定时回退 eigh + 特征值下限。
      torch::Tensor A;
      bool ok = false;
      try {
        auto Lmat = torch::linalg_cholesky(cov_r);
        A = torch::cholesky_inverse(Lmat);
        ok = torch::isfinite(A).all().item<bool>();
      } catch (const std::exception&) {
        ok = false;
      }
      if (!ok) {
        try {
          auto eigh = torch::linalg_eigh(cov_r);
          auto evals = std::get<0>(eigh).clamp_min(ridge);
          auto evecs = std::get<1>(eigh);
          A = torch::matmul(evecs * evals.reciprocal().unsqueeze(0), evecs.t());
          ok = torch::isfinite(A).all().item<bool>();
        } catch (const std::exception&) {
          ok = false;
        }
      }
      if (!ok) {
        whiten_[wkey].erase(l);
        continue;
      }

      LayerWhiten entry;
      for (const auto& bank_key : {std::string("attr"), std::string("obj")}) {
        if (wkey != "shared" && wkey != bank_key) continue;
        auto n = class_N_[l][bank_key];
        auto valid = n > 0;
        auto mu = class_sum_[l][bank_key] / n.clamp_min(1.0).unsqueeze(-1);
        mu = torch::where(valid.unsqueeze(-1), mu, torch::zeros_like(mu));
        auto M = torch::matmul(mu, A);          // [C, D]
        auto q = (M * mu).sum(-1);              // [C]
        entry.banks[bank_key] = WhitenEntry{M, q, valid};
      }
      whiten_[wkey][l] = std::move(entry);
    }
  }
  dirty_ = false;
}

void PatchMemoryBank::sync_stats(Comm* comm) {
  if (comm == nullptr || comm->world_size() <= 1) return;
  // 扁平化所有统计量 → 增量 all_reduce → 回写。
  // 键顺序必须跨 rank 一致（map 按字典序遍历）。
  std::map<std::string, torch::Tensor> flat;
  auto add = [&](const std::string& name, const torch::Tensor& t) {
    flat[name] = t.detach().to(torch::kFloat64).clone();
  };
  for (const auto& k : gkeys_) {
    for (int64_t l = 0; l < opts_.n_layers; ++l) {
      add("g_N_" + k + "_" + std::to_string(l), g_N_[k][l]);
      add("g_sum_" + k + "_" + std::to_string(l), g_sum_[k][l]);
      add("g_sum_sq_" + k + "_" + std::to_string(l), g_sum_sq_[k][l]);
    }
  }
  for (int64_t l = 0; l < opts_.n_layers; ++l) {
    for (const auto& bk : {"attr", "obj"}) {
      add("class_N_" + std::to_string(l) + "_" + bk, class_N_[l][bk]);
      add("class_sum_" + std::to_string(l) + "_" + bk, class_sum_[l][bk]);
    }
  }
  // 增量 = flat - synced（首次同步直接取 flat）
  for (auto& kv : flat) {
    auto it = synced_.find(kv.first);
    if (it != synced_.end()) {
      kv.second = kv.second - it->second;
    }
    comm->allreduce_sum(kv.second);
    if (it != synced_.end()) {
      kv.second = kv.second + it->second;
    }
    kv.second = kv.second.to(torch::kFloat32);
  }
  synced_.clear();
  for (const auto& kv : flat) synced_[kv.first] = kv.second.to(torch::kFloat64).clone();
  has_synced_ = true;

  // 回写
  auto get = [&](const std::string& name) -> torch::Tensor {
    auto it = flat.find(name);
    if (it == flat.end()) throw std::runtime_error("memory bank sync: 缺少 " + name);
    return it->second;
  };
  for (const auto& k : gkeys_) {
    for (int64_t l = 0; l < opts_.n_layers; ++l) {
      auto s = std::to_string(l);
      g_N_[k][l] = get("g_N_" + k + "_" + s).reshape({});
      g_sum_[k][l] = get("g_sum_" + k + "_" + s);
      g_sum_sq_[k][l] = get("g_sum_sq_" + k + "_" + s);
    }
  }
  for (int64_t l = 0; l < opts_.n_layers; ++l) {
    auto s = std::to_string(l);
    for (const auto& bk : {"attr", "obj"}) {
      class_N_[l][bk] = get("class_N_" + s + "_" + bk);
      class_sum_[l][bk] = get("class_sum_" + s + "_" + bk);
    }
  }
  dirty_ = true;
  refresh();
}

std::pair<torch::Tensor, torch::Tensor> PatchMemoryBank::class_scores(
    const torch::Tensor& per_layer_patches, const std::string& bank_key,
    const c10::optional<torch::Tensor>& layer_weights,
    const c10::optional<torch::Tensor>& patch_weights) {
  const int64_t B = per_layer_patches.size(0);
  const auto device = per_layer_patches.device();
  ensure_device(device);
  const int64_t n_classes = bank_key == "attr" ? opts_.n_attrs : opts_.n_objs;
  const std::string wkey = opts_.cov_mode == "branch" ? bank_key : "shared";

  auto acc = torch::zeros({B, n_classes}, torch::dtype(torch::kFloat32).device(device));
  auto w_sum = torch::zeros({B}, torch::dtype(torch::kFloat32).device(device));
  auto valid = torch::zeros({n_classes}, torch::dtype(torch::kBool).device(device));

  const int64_t L = std::min(per_layer_patches.size(1), opts_.n_layers);
  auto per_layer_map = whiten_.find(wkey);
  if (per_layer_map == whiten_.end()) {
    return {acc, valid};
  }
  for (int64_t l = 0; l < L; ++l) {
    auto it = per_layer_map->second.find(l);
    if (it == per_layer_map->second.end()) continue;
    auto bit = it->second.banks.find(bank_key);
    if (bit == it->second.banks.end()) continue;
    const auto& M = bit->second.M;
    const auto& q = bit->second.q;
    const auto& class_valid = bit->second.valid;

    auto x = prep(per_layer_patches.select(1, l));  // [B, K, D]
    auto xM = torch::matmul(x, M.t());              // [B, K, C]
    auto s = xM - 0.5 * q.view({1, 1, -1});

    if (patch_weights.has_value()) {
      auto w = patch_weights->select(1, l).unsqueeze(-1);  // [B, K, 1]
      s = (s * w).sum(1) / w.sum(1).clamp_min(1e-6);
    } else {
      s = s.mean(1);
    }
    torch::Tensor wl;
    if (layer_weights.has_value()) {
      wl = layer_weights->select(1, l);  // [B]
    } else {
      wl = torch::ones({B}, torch::dtype(torch::kFloat32).device(device));
    }
    acc += s * wl.unsqueeze(-1);
    w_sum += wl;
    valid = torch::logical_or(valid, class_valid);
  }
  acc = acc / w_sum.clamp_min(1e-6).unsqueeze(-1);
  acc = acc * valid.unsqueeze(0).to(acc.dtype());
  return {acc, valid};
}

torch::Tensor PatchMemoryBank::row_zscore_impl(const torch::Tensor& x,
                                              const torch::Tensor& valid) {
  auto denom = valid.sum().clamp_min(1.0);
  auto mean = (x * valid.unsqueeze(0)).sum(-1, /*keepdim=*/true) / denom;
  auto var = (((x - mean) * (x - mean)) * valid.unsqueeze(0))
                 .sum(-1, /*keepdim=*/true) / denom;
  return (x - mean) / var.clamp_min(0.0).sqrt().clamp_min(1e-6);
}

PatchMemoryBank::ClassBiases PatchMemoryBank::compute_class_biases(
    const torch::Tensor& attr_patches, const torch::Tensor& obj_patches,
    const torch::Tensor& all_id_pair, double alpha,
    const c10::optional<torch::Tensor>& attr_layer_weights,
    const c10::optional<torch::Tensor>& obj_layer_weights,
    const c10::optional<torch::Tensor>& attr_patch_weights,
    const c10::optional<torch::Tensor>& obj_patch_weights) {
  torch::NoGradGuard no_grad;
  const int64_t B = attr_patches.size(0);
  const auto device = attr_patches.device();
  const int64_t n_pairs = all_id_pair.size(0);
  ClassBiases out;
  out.bias = torch::zeros({B, n_pairs}, torch::dtype(torch::kFloat32).device(device));
  out.valid = torch::zeros({n_pairs}, torch::dtype(torch::kBool).device(device));
  out.bias_a = torch::zeros({B, opts_.n_attrs}, torch::dtype(torch::kFloat32).device(device));
  out.valid_a = torch::zeros({opts_.n_attrs}, torch::dtype(torch::kBool).device(device));
  out.bias_o = torch::zeros({B, opts_.n_objs}, torch::dtype(torch::kFloat32).device(device));
  out.valid_o = torch::zeros({opts_.n_objs}, torch::dtype(torch::kBool).device(device));
  if (!built_ || whiten_.empty()) return out;

  auto [s_a, valid_a] = class_scores(attr_patches, "attr", attr_layer_weights,
                                     attr_patch_weights);
  auto [s_o, valid_o] = class_scores(obj_patches, "obj", obj_layer_weights,
                                     obj_patch_weights);

  auto aids = all_id_pair.select(1, 0).to(device, torch::kLong);
  auto oids = all_id_pair.select(1, 1).to(device, torch::kLong);
  auto s_pair = s_a.index_select(1, aids) + s_o.index_select(1, oids);
  auto valid = torch::logical_and(valid_a.index_select(0, aids),
                                  valid_o.index_select(0, oids));
  auto b = s_pair;
  if (opts_.row_zscore) {
    b = row_zscore_impl(b, valid.to(b.dtype()));
  }
  b = b * valid.unsqueeze(0).to(b.dtype());
  out.bias = alpha * b;
  out.valid = valid;

  auto b_a = s_a, b_o = s_o;
  if (opts_.row_zscore) {
    b_a = row_zscore_impl(b_a, valid_a.to(b_a.dtype()));
    b_o = row_zscore_impl(b_o, valid_o.to(b_o.dtype()));
  }
  b_a = b_a * valid_a.unsqueeze(0).to(b_a.dtype());
  b_o = b_o * valid_o.unsqueeze(0).to(b_o.dtype());
  out.bias_a = alpha * b_a;
  out.valid_a = valid_a;
  out.bias_o = alpha * b_o;
  out.valid_o = valid_o;
  return out;
}

std::pair<torch::Tensor, torch::Tensor> PatchMemoryBank::compute_logit_biases(
    const torch::Tensor& attr_patches, const torch::Tensor& obj_patches,
    const torch::Tensor& all_id_pair, double alpha,
    const c10::optional<torch::Tensor>& attr_layer_weights,
    const c10::optional<torch::Tensor>& obj_layer_weights,
    const c10::optional<torch::Tensor>& attr_patch_weights,
    const c10::optional<torch::Tensor>& obj_patch_weights) {
  auto cb = compute_class_biases(attr_patches, obj_patches, all_id_pair, alpha,
                                 attr_layer_weights, obj_layer_weights,
                                 attr_patch_weights, obj_patch_weights);
  return {cb.bias, cb.valid};
}

std::map<std::string, torch::Tensor> PatchMemoryBank::state_dict() const {
  std::map<std::string, torch::Tensor> d;
  for (const auto& k : gkeys_) {
    for (int64_t l = 0; l < opts_.n_layers; ++l) {
      auto s = std::to_string(l);
      d["g_N_" + k + "_" + s] = g_N_.at(k)[l].detach().cpu().clone();
      d["g_sum_" + k + "_" + s] = g_sum_.at(k)[l].detach().cpu().clone();
      d["g_sum_sq_" + k + "_" + s] = g_sum_sq_.at(k)[l].detach().cpu().clone();
    }
  }
  for (int64_t l = 0; l < opts_.n_layers; ++l) {
    auto s = std::to_string(l);
    for (const auto& bk : {"attr", "obj"}) {
      d["class_N_" + s + "_" + bk] = class_N_[l].at(bk).detach().cpu().clone();
      d["class_sum_" + s + "_" + bk] = class_sum_[l].at(bk).detach().cpu().clone();
    }
  }
  return d;
}

void PatchMemoryBank::load_state_dict(
    const std::map<std::string, torch::Tensor>& tensors,
    const std::map<std::string, std::string>& meta) {
  auto check_meta = [&](const std::string& key, int64_t expected) {
    auto it = meta.find(key);
    if (it != meta.end()) {
      int64_t v = std::stoll(it->second);
      if (v != expected) {
        throw std::runtime_error("memory bank 元信息不匹配: " + key);
      }
    }
  };
  check_meta("dim", opts_.dim);
  check_meta("n_layers", opts_.n_layers);
  check_meta("n_attrs", opts_.n_attrs);
  check_meta("n_objs", opts_.n_objs);
  auto fm = meta.find("feature_mode");
  if (fm != meta.end() && fm->second != opts_.feature_mode) {
    throw std::runtime_error("memory bank feature_mode 不匹配: checkpoint " +
                             fm->second + " vs 当前 " + opts_.feature_mode);
  }
  auto cm = meta.find("cov_mode");
  if (cm != meta.end() && cm->second != opts_.cov_mode) {
    throw std::runtime_error("memory bank cov_mode 不匹配: checkpoint " +
                             cm->second + " vs 当前 " + opts_.cov_mode);
  }
  auto li = meta.find("layer_indices");
  if (li != meta.end()) {
    std::ostringstream cur;
    for (size_t i = 0; i < opts_.layer_indices.size(); ++i) {
      if (i) cur << ",";
      cur << opts_.layer_indices[i];
    }
    if (li->second != cur.str()) {
      throw std::runtime_error("memory bank layer_indices 不匹配");
    }
  }
  device_set_ = false;
  has_synced_ = false;
  synced_.clear();
  // 兼容 legacy v2 格式（global_* -> shared）
  bool legacy = tensors.find("g_N_attr_0") == tensors.end() &&
                tensors.find("g_N_shared_0") == tensors.end();
  auto find = [&](const std::string& key) -> torch::Tensor {
    auto it = tensors.find(key);
    if (it == tensors.end()) throw std::runtime_error("memory bank: 缺少张量 " + key);
    return it->second.to(torch::kFloat32);
  };
  for (const auto& k : gkeys_) {
    for (int64_t l = 0; l < opts_.n_layers; ++l) {
      auto s = std::to_string(l);
      if (legacy) {
        if (k != "shared") continue;
        g_N_[k][l] = find("global_N_" + s).reshape({});
        g_sum_[k][l] = find("global_sum_" + s);
        g_sum_sq_[k][l] = find("global_sum_sq_" + s);
      } else {
        g_N_[k][l] = find("g_N_" + k + "_" + s).reshape({});
        g_sum_[k][l] = find("g_sum_" + k + "_" + s);
        g_sum_sq_[k][l] = find("g_sum_sq_" + k + "_" + s);
      }
    }
  }
  for (int64_t l = 0; l < opts_.n_layers; ++l) {
    auto s = std::to_string(l);
    for (const auto& bk : {"attr", "obj"}) {
      class_N_[l][bk] = find("class_N_" + s + "_" + bk);
      class_sum_[l][bk] = find("class_sum_" + s + "_" + bk);
    }
  }
  for (const auto& k : gkeys_) whiten_[k].clear();
  built_ = true;
  dirty_ = true;
  refresh();
}

std::string PatchMemoryBank::summary() const {
  if (!built_) return "PatchMemoryBank — 空（冷启动）";
  std::ostringstream os;
  os << "PatchMemoryBank topk=" << opts_.topk << " eps=" << opts_.epsilon
     << " refresh=" << opts_.refresh_every
     << " l2norm=" << (opts_.l2norm ? "true" : "false")
     << " row_zscore=" << (opts_.row_zscore ? "true" : "false") << "\n";
  os << "  cov=" << opts_.cov_mode << " feature=" << opts_.feature_mode << "\n";
  os << "  layers ready: ";
  for (size_t i = 0; i < gkeys_.size(); ++i) {
    if (i) os << ", ";
    int ready = 0;
    auto it = whiten_.find(gkeys_[i]);
    if (it != whiten_.end()) ready = static_cast<int>(it->second.size());
    os << gkeys_[i] << " " << ready << "/" << opts_.n_layers;
  }
  return os.str();
}

// -----------------------------------------------------------------------------
//  配置辅助
// -----------------------------------------------------------------------------
std::string feature_mode_from_cfg(const Config& cfg) {
  std::string mode = cfg.get_string("memory_bank_decouple_mode", "evidence");
  if (mode != "none" && mode != "value" && mode != "evidence") {
    throw std::runtime_error("memory_bank_decouple_mode 必须为 none|value|evidence");
  }
  bool center = cfg.get_bool("memory_bank_image_center", true);
  return mode + "/" + (center ? "c" : "n");
}

PatchMemoryBank::Options memory_bank_options_from_cfg(
    const Config& cfg, int64_t n_attrs, int64_t n_objs, int64_t n_layers,
    const std::vector<int64_t>& layer_indices) {
  PatchMemoryBank::Options o;
  o.dim = cfg.get_int("dim", 768);
  o.n_layers = n_layers;
  o.n_attrs = n_attrs;
  o.n_objs = n_objs;
  o.epsilon = cfg.get_double("memory_bank_epsilon", 0.1);
  o.topk = cfg.get_int("memory_bank_topk", 10);
  o.layer_indices = layer_indices;
  o.refresh_every = cfg.get_int("memory_bank_refresh_every", 1);
  o.l2norm = cfg.get_bool("memory_bank_l2norm", true);
  o.row_zscore = cfg.get_bool("memory_bank_row_zscore", true);
  o.cov_mode = cfg.get_string("memory_bank_cov", "branch");
  o.feature_mode = feature_mode_from_cfg(cfg);
  return o;
}

}  // namespace quaddec
