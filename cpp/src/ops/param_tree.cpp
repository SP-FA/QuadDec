// =============================================================================
//  参数树实现
//
//  说明：`set_data` / `copy_` 都作用于底层 TensorImpl（浅拷贝共享），因此
//  模块成员保存的张量副本会同步反映设备迁移与权重加载结果，不需重新绑定。
// =============================================================================
#include "quaddec/core/param_tree.h"

#include <set>
#include <stdexcept>

namespace quaddec {

torch::Tensor& ParamModule::register_param(const std::string& name,
                                           torch::Tensor tensor,
                                           bool requires_grad) {
  // 若传入的是非叶子张量（带有 grad_fn，例如从 TorchScript 权重直接转换而来），
  // 先 detach 成独立叶子，否则优化器无法对其进行优化。
  if (tensor.defined() && tensor.grad_fn() != nullptr) {
    tensor = tensor.detach();
  }
  tensor.set_requires_grad(requires_grad);
  params_.emplace_back(name, tensor);
  return params_.back().second;
}

torch::Tensor& ParamModule::register_buffer(const std::string& name,
                                            torch::Tensor tensor) {
  tensor.set_requires_grad(false);
  buffers_.emplace_back(name, tensor);
  return buffers_.back().second;
}

void ParamModule::add_submodule(ParamModule& child, const std::string& prefix) {
  auto full = [&](const std::string& name) {
    return prefix.empty() ? name : (prefix + "." + name);
  };
  for (const auto& kv : child.named_params()) {
    params_.emplace_back(full(kv.first), kv.second);
  }
  for (const auto& kv : child.named_state()) {
    // 仅补充缓冲区（参数已在 named_params 中合并）
    bool is_param = false;
    for (const auto& p : child.named_params()) {
      if (p.first == kv.first) { is_param = true; break; }
    }
    if (!is_param) buffers_.emplace_back(full(kv.first), kv.second);
  }
  children_.emplace_back(&child, prefix);
}

void ParamModule::resync_from_children() {
  // 重建由子模块贡献的条目，保留父模块自己注册的条目。
  std::set<std::string> child_names;
  for (auto& c : children_) {
    if (!c.first) continue;
    const std::string& pre = c.second;
    auto full = [&](const std::string& n) {
      return pre.empty() ? n : (pre + "." + n);
    };
    for (auto& kv : c.first->named_params()) child_names.insert(full(kv.first));
    for (auto& kv : c.first->named_state()) {
      bool is_param = false;
      for (auto& p : c.first->named_params()) {
        if (p.first == kv.first) { is_param = true; break; }
      }
      if (!is_param) child_names.insert(full(kv.first));
    }
  }
  std::vector<std::pair<std::string, torch::Tensor>> own_params, own_buffers;
  for (auto& kv : params_) {
    if (!child_names.count(kv.first)) own_params.push_back(kv);
  }
  for (auto& kv : buffers_) {
    if (!child_names.count(kv.first)) own_buffers.push_back(kv);
  }
  // 追加子模块当前状态（子模块内部可能又递归包含子模块）
  for (auto& c : children_) {
    if (!c.first) continue;
    const std::string& pre = c.second;
    auto full = [&](const std::string& n) {
      return pre.empty() ? n : (pre + "." + n);
    };
    for (auto& kv : c.first->named_params()) own_params.emplace_back(full(kv.first), kv.second);
    for (auto& kv : c.first->named_state()) {
      bool is_param = false;
      for (auto& p : c.first->named_params()) {
        if (p.first == kv.first) { is_param = true; break; }
      }
      if (!is_param) own_buffers.emplace_back(full(kv.first), kv.second);
    }
  }
  params_ = std::move(own_params);
  buffers_ = std::move(own_buffers);
}

torch::Tensor* ParamModule::find(const std::string& name) {
  for (auto& kv : params_) {
    if (kv.first == name) return &kv.second;
  }
  for (auto& kv : buffers_) {
    if (kv.first == name) return &kv.second;
  }
  return nullptr;
}

const torch::Tensor* ParamModule::find(const std::string& name) const {
  for (const auto& kv : params_) {
    if (kv.first == name) return &kv.second;
  }
  for (const auto& kv : buffers_) {
    if (kv.first == name) return &kv.second;
  }
  return nullptr;
}

std::vector<torch::Tensor> ParamModule::parameters() const {
  std::vector<torch::Tensor> out;
  out.reserve(params_.size());
  for (const auto& kv : params_) out.push_back(kv.second);
  return out;
}

std::vector<std::pair<std::string, torch::Tensor>> ParamModule::named_state() const {
  std::vector<std::pair<std::string, torch::Tensor>> out = params_;
  for (const auto& kv : buffers_) out.push_back(kv);
  return out;
}

std::vector<torch::Tensor> ParamModule::trainable_parameters() const {
  std::vector<torch::Tensor> out;
  for (const auto& kv : params_) {
    if (kv.second.requires_grad()) out.push_back(kv.second);
  }
  return out;
}

void ParamModule::to(const torch::Device& device,
                     c10::optional<torch::ScalarType> dtype) {
  // 1) 递归迁移子模块（子模块会修改自己成员张量所指的 TensorImpl）。
  for (auto& c : children_) {
    if (c.first) c.first->to(device, dtype);
  }
  // 2) 本层自己拥有的张量（不属于任何子模块）原地迁移。
  std::set<std::string> child_names;
  for (auto& c : children_) {
    if (!c.first) continue;
    const std::string& pre = c.second;
    auto full = [&](const std::string& n) {
      return pre.empty() ? n : (pre + "." + n);
    };
    for (auto& kv : c.first->named_params()) child_names.insert(full(kv.first));
    for (auto& kv : c.first->named_state()) {
      bool is_param = false;
      for (auto& p : c.first->named_params()) {
        if (p.first == kv.first) { is_param = true; break; }
      }
      if (!is_param) child_names.insert(full(kv.first));
    }
  }
  auto move_one = [&](torch::Tensor& t) {
    if (!t.defined()) return;
    if (t.device() == device &&
        (!dtype.has_value() || t.scalar_type() == *dtype)) {
      return;
    }
    auto moved = dtype.has_value() ? t.to(device, *dtype) : t.to(device);
    t.set_data(moved);
  };
  for (auto& kv : params_) {
    if (!child_names.count(kv.first)) move_one(kv.second);
  }
  for (auto& kv : buffers_) {
    if (!child_names.count(kv.first)) move_one(kv.second);
  }
  // 3) 从子模块刷新本层对子模块参数的引用（子模块 to() 后其成员已指向新存储）。
  for (auto& c : children_) {
    if (!c.first) continue;
    const std::string& pre = c.second;
    auto full = [&](const std::string& n) {
      return pre.empty() ? n : (pre + "." + n);
    };
    for (auto& kv : params_) {
      for (auto& cp : c.first->named_params()) {
        if (full(cp.first) == kv.first) kv.second = cp.second;
      }
    }
    for (auto& kv : buffers_) {
      for (auto& cs : c.first->named_state()) {
        if (full(cs.first) == kv.first) {
          bool is_param = false;
          for (auto& cp : c.first->named_params()) {
            if (cp.first == cs.first) { is_param = true; break; }
          }
          if (!is_param) kv.second = cs.second;
        }
      }
    }
  }
}

int64_t ParamModule::num_parameters(bool only_trainable) const {
  int64_t total = 0;
  for (const auto& kv : params_) {
    if (only_trainable && !kv.second.requires_grad()) continue;
    total += kv.second.numel();
  }
  return total;
}

void ParamModule::set_requires_grad_all(bool flag) {
  for (auto& kv : params_) {
    if (kv.second.is_leaf()) kv.second.set_requires_grad(flag);
  }
}

std::vector<std::pair<std::string, torch::Tensor>> ParamModule::state_dict() const {
  return named_state();
}

std::pair<int64_t, int64_t> ParamModule::load_state_dict(
    const std::vector<std::pair<std::string, torch::Tensor>>& sd,
    const std::string& name_prefix) {
  int64_t loaded = 0, skipped = 0;
  torch::NoGradGuard no_grad;
  std::map<std::string, torch::Tensor> src;
  for (const auto& kv : sd) src[kv.first] = kv.second;
  auto load_one = [&](torch::Tensor& dst, const std::string& key) {
    auto it = src.find(key);
    if (it == src.end() || it->second.sizes() != dst.sizes()) {
      ++skipped;
      return;
    }
    dst.copy_(it->second.to(dst.device(), dst.dtype()));
    ++loaded;
  };
  for (auto& kv : params_) {
    std::string key = name_prefix.empty() ? kv.first : (name_prefix + "." + kv.first);
    load_one(kv.second, key);
  }
  for (auto& kv : buffers_) {
    std::string key = name_prefix.empty() ? kv.first : (name_prefix + "." + kv.first);
    load_one(kv.second, key);
  }
  return {loaded, skipped};
}

}  // namespace quaddec
