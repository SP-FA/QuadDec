// =============================================================================
//  参数树（ParameterTree）
//
//  LibTorch 的 nn::Module 不允许参数名包含 '.'，无法直接复用 Python 的
//  state_dict 键名（如 "backbone.lrpm_modules.0.down_proj.weight"）。
//  本模块提供轻量的参数/缓冲区注册表：键名直接使用 Python 风格的完整
//  点分路径，使 C++ 可零转换地加载/保存 Python checkpoint。
//
//  每个模型模块继承 ParamModule，并在构造时通过 register_param /
//  register_buffer 注册张量，然后在 forward 中直接引用对应的 Tensor 成员。
// =============================================================================
#pragma once

#include <torch/torch.h>
#include <map>
#include <string>
#include <vector>

namespace quaddec {

class ParamModule {
 public:
  virtual ~ParamModule() = default;

  /// 注册可训练参数（requires_grad 由调用方决定，默认 true）。
  /// 返回注册后的张量引用（可直接赋给模块成员）。
  torch::Tensor& register_param(const std::string& name, torch::Tensor tensor,
                                bool requires_grad = true);

  /// 注册缓冲区（不参与梯度，但随模型移动设备 / 保存在 state_dict 中）。
  torch::Tensor& register_buffer(const std::string& name, torch::Tensor tensor);

  /// 注册子模块，将子模块的参数以 prefix.name 合并到本模块命名空间。
  void add_submodule(ParamModule& child, const std::string& prefix);

  /// 重新从子模块同步 params_/buffers_（当子模块在 add_submodule 之后
  /// 又注册了新参数时需要调用，例如 CLIP2 绑定词表时创建的 prompt_tuner 参数）。
  void resync_from_children();

  /// 按名称查找已注册参数或缓冲区。
  torch::Tensor* find(const std::string& name);
  const torch::Tensor* find(const std::string& name) const;

  /// 所有参数（按注册顺序）。
  const std::vector<std::pair<std::string, torch::Tensor>>& named_params() const {
    return params_;
  }
  std::vector<torch::Tensor> parameters() const;

  /// 所有参数 + 缓冲区（按注册顺序）—— 对应 state_dict。
  std::vector<std::pair<std::string, torch::Tensor>> named_state() const;

  /// 只包含 requires_grad 的参数（优化器使用）。
  std::vector<torch::Tensor> trainable_parameters() const;

  /// 整体迁移到设备 / dtype。
  void to(const torch::Device& device,
          c10::optional<torch::ScalarType> dtype = c10::nullopt);

  /// 统计参数量。
  int64_t num_parameters(bool only_trainable = false) const;

  /// 冻结/解冻所有参数（用于 Stage 1 等）。
  void set_requires_grad_all(bool flag);

  // ---- 状态字典读写（按名字匹配）-------------------------------------------
  /// 导出所有参数与缓冲区（CPU clone 由调用方决定）。
  std::vector<std::pair<std::string, torch::Tensor>> state_dict() const;

  /// 容错加载：只加载名称与形状都匹配的项，返回 (loaded, skipped)。
  std::pair<int64_t, int64_t> load_state_dict(
      const std::vector<std::pair<std::string, torch::Tensor>>& sd,
      const std::string& name_prefix = "");

  /// 设置训练/评估模式标志（供 dropout / BN 使用），并递归应用到子模块。
  bool is_training() const { return training_; }
  virtual void train(bool on = true) {
    training_ = on;
    for (auto& c : children_) {
      if (c.first) c.first->train(on);
    }
  }
  void eval() { train(false); }

 protected:
  std::vector<std::pair<std::string, torch::Tensor>> params_;
  std::vector<std::pair<std::string, torch::Tensor>> buffers_;
  // 子模块指针与命名前缀：用于递归设备迁移与重新同步参数引用
  std::vector<std::pair<ParamModule*, std::string>> children_;
  bool training_ = true;
};

}  // namespace quaddec
