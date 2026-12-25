// =============================================================================
//  Checkpoint 读写实现
// =============================================================================
#include "quaddec/training/checkpoint.h"

#include "quaddec/ops/memory_bank.h"
#include "quaddec/utils/logger.h"

#include <filesystem>
#include <fstream>
#include <sstream>

namespace quaddec {

namespace {

void write_pickle_dict(PickleValue& root, const std::string& key,
                       const PicklePtr& value) {
  root.pairs.emplace_back(pick_string(key), value);
}

}  // namespace

void save_checkpoint(const std::string& path, const ModelBase& model,
                     const CheckpointMeta& meta) {
  auto root = pick_dict();
  auto sd = pick_dict();
  for (const auto& kv : model.state_dict()) {
    sd->pairs.emplace_back(pick_string(kv.first),
                           pick_tensor(kv.second.detach().to(torch::kCPU)));
  }
  write_pickle_dict(*root, "model_state_dict", sd);
  write_pickle_dict(*root, "epoch", pick_int(meta.epoch));
  auto bm = pick_dict();
  for (const auto& kv : meta.best_metric) {
    bm->pairs.emplace_back(pick_string(kv.first), pick_float(kv.second));
  }
  write_pickle_dict(*root, "best_metric", bm);
  auto loss = pick_dict();
  for (const auto& kv : meta.loss_history) {
    auto l = pick_list();
    for (double v : kv.second) l->items.push_back(pick_float(v));
    loss->pairs.emplace_back(pick_string(kv.first), l);
  }
  write_pickle_dict(*root, "loss", loss);
  auto extra = pick_dict();
  for (const auto& kv : meta.extra) {
    extra->pairs.emplace_back(pick_string(kv.first), pick_string(kv.second));
  }
  write_pickle_dict(*root, "extra", extra);
  std::filesystem::path p(path);
  if (p.has_parent_path()) {
    std::error_code ec;
    std::filesystem::create_directories(p.parent_path(), ec);
  }
  save_torch_file(path, root);
}

CheckpointData load_checkpoint(const std::string& path) {
  auto root = load_torch_file(path);
  if (!root->is_dict()) {
    throw std::runtime_error("checkpoint: 文件顶层不是 dict: " + path);
  }
  CheckpointData out;
  if (auto sd = root->get("model_state_dict")) {
    if (sd->is_dict()) {
      for (const auto& kv : sd->pairs) {
        if (kv.first && kv.first->is_string() && kv.second->is_tensor()) {
          out.state_dict[kv.first->as_string()] = kv.second->as_tensor();
        }
      }
    } else if (sd->is_tensor()) {
      // 兼容直接保存 state_dict 的情形：按顶层键读取
      for (const auto& kv : root->pairs) {
        if (kv.first && kv.first->is_string() && kv.second->is_tensor()) {
          out.state_dict[kv.first->as_string()] = kv.second->as_tensor();
        }
      }
    }
  } else {
    for (const auto& kv : root->pairs) {
      if (kv.first && kv.first->is_string() && kv.second->is_tensor()) {
        out.state_dict[kv.first->as_string()] = kv.second->as_tensor();
      }
    }
  }
  if (auto e = root->get("epoch")) out.meta.epoch = e->as_int();
  if (auto bm = root->get("best_metric"); bm && bm->is_dict()) {
    for (const auto& kv : bm->pairs) {
      if (kv.first && kv.first->is_string()) {
        try {
          out.meta.best_metric[kv.first->as_string()] = kv.second->as_number();
        } catch (...) {}
      }
    }
  }
  if (auto loss = root->get("loss"); loss && loss->is_dict()) {
    for (const auto& kv : loss->pairs) {
      if (kv.first && kv.first->is_string() && kv.second->is_list()) {
        std::vector<double> vals;
        for (const auto& x : kv.second->items) {
          try { vals.push_back(x->as_number()); } catch (...) {}
        }
        out.meta.loss_history[kv.first->as_string()] = vals;
      }
    }
  }
  out.has_optimizer_state = root->get("optimizer_state_dict") != nullptr;
  return out;
}

std::pair<int64_t, int64_t> apply_state_dict(
    ModelBase& model, const std::map<std::string, torch::Tensor>& sd) {
  std::vector<std::pair<std::string, torch::Tensor>> vec(sd.begin(), sd.end());
  return model.load_state_dict(vec, "");
}

void save_memory_bank_file(const std::string& path, const PatchMemoryBank& bank,
                           int64_t epoch) {
  auto root = pick_dict();
  for (const auto& kv : bank.state_dict()) {
    root->pairs.emplace_back(pick_string(kv.first), pick_tensor(kv.second));
  }
  auto meta = pick_dict();
  meta->pairs.emplace_back(pick_string("dim"), pick_int(bank.dim()));
  meta->pairs.emplace_back(pick_string("n_layers"), pick_int(bank.n_layers()));
  meta->pairs.emplace_back(pick_string("n_attrs"), pick_int(bank.n_attrs()));
  meta->pairs.emplace_back(pick_string("n_objs"), pick_int(bank.n_objs()));
  meta->pairs.emplace_back(pick_string("feature_mode"), pick_string(bank.feature_mode()));
  meta->pairs.emplace_back(pick_string("cov_mode"), pick_string(bank.cov_mode()));
  root->pairs.emplace_back(pick_string("_meta"), meta);
  root->pairs.emplace_back(pick_string("_epoch"), pick_int(epoch));
  std::filesystem::path p(path);
  if (p.has_parent_path()) {
    std::error_code ec;
    std::filesystem::create_directories(p.parent_path(), ec);
  }
  save_torch_file(path, root);
}

void load_memory_bank_file(const std::string& path, PatchMemoryBank& bank) {
  auto root = load_torch_file(path);
  std::map<std::string, torch::Tensor> tensors;
  std::map<std::string, std::string> meta;
  if (auto m = root->get("_meta"); m && m->is_dict()) {
    for (const auto& kv : m->pairs) {
      if (!kv.first->is_string()) continue;
      const std::string& k = kv.first->as_string();
      if (kv.second->is_string()) meta[k] = kv.second->as_string();
      else if (kv.second->is_int()) meta[k] = std::to_string(kv.second->as_int());
    }
  }
  for (const auto& kv : root->pairs) {
    if (!kv.first->is_string()) continue;
    const std::string& k = kv.first->as_string();
    if (k == "_meta" || k == "_epoch" || k == "_layer_indices") continue;
    if (kv.second->is_tensor()) tensors[k] = kv.second->as_tensor();
  }
  bank.load_state_dict(tensors, meta);
}

}  // namespace quaddec
