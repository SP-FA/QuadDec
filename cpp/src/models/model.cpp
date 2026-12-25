// =============================================================================
//  模型基类与注册表实现
// =============================================================================
#include "quaddec/models/model.h"

namespace quaddec {

void ModelOutput::extract_diag() {
  if (!has_diag || !diag_k.defined()) return;
  auto kc = diag_k.cpu();
  k_mean = kc[0].item<double>();
  k_min = static_cast<int64_t>(kc[1].item<double>());
  k_max = static_cast<int64_t>(kc[2].item<double>());
  degen = kc[3].item<double>();
  if (diag_layer.defined()) {
    auto lc = diag_layer.cpu();
    const int64_t L = lc.size(1);
    layer_mean.resize(L);
    layer_k_frac.resize(L);
    layer_focus.resize(L);
    for (int64_t l = 0; l < L; ++l) {
      layer_mean[l] = lc[0][l].item<double>();
      layer_k_frac[l] = lc[1][l].item<double>();
      layer_focus[l] = lc[2][l].item<double>();
    }
  }
}

std::pair<int64_t, int64_t> ModelBase::load_stage1_pretrained(
    const std::vector<std::pair<std::string, torch::Tensor>>& sd) {
  return load_state_dict(sd, "");
}

ModelRegistry& ModelRegistry::instance() {
  static ModelRegistry reg;
  return reg;
}

void ModelRegistry::register_model(const std::string& name, Factory factory) {
  factories_[name] = std::move(factory);
}

ModelPtr ModelRegistry::create(const std::string& name,
                               const class Config& cfg) const {
  auto it = factories_.find(name);
  if (it == factories_.end()) {
    throw std::runtime_error("ModelRegistry: 未注册的模型 '" + name + "'");
  }
  return it->second(cfg);
}

std::vector<std::string> ModelRegistry::registered_names() const {
  std::vector<std::string> out;
  for (const auto& kv : factories_) out.push_back(kv.first);
  return out;
}

}  // namespace quaddec
