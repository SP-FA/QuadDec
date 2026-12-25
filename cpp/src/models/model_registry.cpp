// =============================================================================
//  模型注册（扩展点：新增模型在此注册工厂函数）
// =============================================================================
#include "quaddec/models/model.h"

#include "quaddec/models/core.h"
#include "quaddec/models/cspq.h"
#include "quaddec/distributed/process_group.h"
#include "quaddec/utils/config.h"

#include <memory>
#include <stdexcept>

namespace quaddec {

namespace {

/// 从配置构造模型并统一迁移到指定设备。
template <typename ModelT>
std::shared_ptr<ModelT> build_model_on_device(const Config& cfg) {
  auto m = std::make_shared<ModelT>(cfg);
  return m;
}

}  // namespace

// 全局模型工厂（统一注册一次）
const std::map<std::string, ModelRegistry::Factory>& builtin_model_factories() {
  static const std::map<std::string, ModelRegistry::Factory> factories = {
      {"core", [](const Config& cfg) -> ModelPtr {
         return std::make_shared<CORE>(cfg);
       }},
      {"cspq", [](const Config& cfg) -> ModelPtr {
         return std::make_shared<CSPQ>(cfg);
       }},
  };
  return factories;
}

/// 便捷构造：按配置中的 model_name 创建模型。
ModelPtr make_model(const Config& cfg) {
  std::string name = cfg.get_string("model_name", "core");
  auto& factories = builtin_model_factories();
  auto it = factories.find(name);
  if (it == factories.end()) {
    throw std::runtime_error("未知 model_name='" + name + "'");
  }
  return it->second(cfg);
}

/// 列出可用模型名（供 CLI/日志）。
std::vector<std::string> available_models() {
  std::vector<std::string> out;
  for (const auto& kv : builtin_model_factories()) out.push_back(kv.first);
  return out;
}

}  // namespace quaddec
