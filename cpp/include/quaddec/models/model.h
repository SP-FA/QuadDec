// =============================================================================
//  主模型接口（CORE / CSPQ 及后续扩展模型）
//
//  模型统一继承 ModelBase：
//    * 对外提供 forward(batch) 与 criterion 所需的输出字典（结构化结构体）
//    * 通过 ParamModule 维护参数命名与 Python 一致
//    * 可扩展：新模型只需继承 ModelBase 并在 ModelRegistry 注册
// =============================================================================
#pragma once

#include "quaddec/core/param_tree.h"
#include "quaddec/data/dataset.h"
#include "quaddec/utils/config.h"
#include "quaddec/ops/attention.h"
#include "quaddec/ops/clip.h"
#include "quaddec/ops/sparse_patch.h"

#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace quaddec {

/// 模型前向输出的统一数据结构（对应 Python 模型返回的 dict）。
struct ModelOutput {
  torch::Tensor output_v;    // [B, 3, C] (attr, obj, comp)
  torch::Tensor img_cls;     // [B, C]（可未定义）
  torch::Tensor patch_masks; // [B, 1, N_total] bool（可未定义）
  torch::Tensor selector_scores;  // [B, N_total]（可未定义）
  torch::Tensor attn_a;      // [B, H, 1, N_total]（可未定义）
  torch::Tensor type_logits; // CSPQ: [B, 1, num_types]
  torch::Tensor aux_o;       // Stage 1: [B, C]
  torch::Tensor mb_bias;     // 记忆库 pair bias [B, n_pairs]

  // 记忆库导出（可选）
  torch::Tensor per_layer_attr_scores;  // [B, L, Np]
  torch::Tensor per_layer_obj_scores;   // [B, L, Np]
  torch::Tensor per_layer_patches;      // [B, L, Np, D]
  torch::Tensor per_layer_attr_patches; // [B, L, Np, D]
  torch::Tensor per_layer_obj_patches;  // [B, L, Np, D]

  // 词表文本特征（prompt 模式时由模型前向返回，覆盖静态 buffer）
  torch::Tensor vocab_t_a, vocab_t_o, vocab_t_c;
  bool has_vocab_text = false;

  // 诊断信息（延迟设备张量：避免 forward 中多次 .item() 强制同步）
  //   diag_k: [4] float = (k_mean, k_min, k_max, degen)
  //   diag_layer: [3, L] float = (layer_mean, layer_k_frac, layer_focus)
  torch::Tensor diag_k;
  torch::Tensor diag_layer;
  bool has_diag = false;
  // 同步提取后的标量（仅 engine 在打印步调用 extract_diag 后有效）
  double k_mean = 0.0;
  int64_t k_min = 0, k_max = 0;
  double degen = 0.0;
  std::vector<double> layer_mean, layer_k_frac, layer_focus;

  /// 把延迟诊断张量提取为标量（一次 CPU 同步）。
  void extract_diag();

  bool has_mb_data() const {
    return per_layer_patches.defined() && per_layer_attr_scores.defined() &&
           per_layer_obj_scores.defined();
  }
};

/// 模型元信息（用于日志与注册）。
struct ModelSpec {
  std::string name;  // "core" | "cspq"
};

class ModelBase : public ParamModule {
 public:
  virtual ~ModelBase() = default;

  /// 前向计算。
  /// Args: batch（图像与标签），epoch（当前 epoch，用于 prompt 缓存），
  ///       return_mb_data（是否导出记忆库数据）
  virtual ModelOutput forward(const Batch& batch, int64_t epoch,
                              bool return_mb_data, bool stage1) = 0;

  /// 设置当前阶段（"stage1" / "stage2"）。
  virtual void set_stage(const std::string& stage) { stage_ = stage; }
  const std::string& stage() const { return stage_; }

  /// 模型名（"core" / "cspq"）。
  virtual std::string model_name() const = 0;

  /// 设置词表文本嵌入。
  virtual void set_vocab_embeddings(const torch::Tensor& t_a,
                                    const torch::Tensor& t_o,
                                    const torch::Tensor& t_c) {
    vocab_t_a_ = t_a;
    vocab_t_o_ = t_o;
    vocab_t_c_ = t_c;
  }

  /// 绑定 CLIP 文本词表（t_a / t_o 文本与 pair 索引）。
  virtual void bind_vocab(const Vocab& vocab, const SimpleTokenizer& tokenizer) = 0;

  /// Stage 1 冻结：只保留指定前缀的参数可训练（Python train.py 语义）。
  virtual void freeze_for_stage1() = 0;
  /// Stage 2 恢复可训练状态（Stage 1 结束后调用；默认无操作）。
  virtual void restore_stage2_trainable() {}

  /// 获取 CLIP2 主干（对需要同步词表特征的外部模块）。
  virtual CLIP2& backbone() = 0;

  const torch::Tensor& vocab_t_a() const { return vocab_t_a_; }
  const torch::Tensor& vocab_t_o() const { return vocab_t_o_; }
  const torch::Tensor& vocab_t_c() const { return vocab_t_c_; }
  bool has_vocab_embeddings() const { return vocab_t_a_.defined(); }

  /// 从 Stage 1 checkpoint 加载匹配参数（只加载名称与形状匹配的项）。
  std::pair<int64_t, int64_t> load_stage1_pretrained(
      const std::vector<std::pair<std::string, torch::Tensor>>& sd);

  /// 训练/评估模式。
  void set_epoch(int64_t epoch) { current_epoch_ = epoch; }
  int64_t current_epoch() const { return current_epoch_; }

  /// 缓存构造时使用的配置副本（模型可读取自己的超参）。

 protected:
  class Config* config_ptr_ = nullptr;
  std::string stage_ = "stage2";
  int64_t current_epoch_ = -1;
  torch::Tensor vocab_t_a_, vocab_t_o_, vocab_t_c_;
};

using ModelPtr = std::shared_ptr<ModelBase>;

/// 模型注册表与工厂（扩展点：新模型在此注册）。
class ModelRegistry {
 public:
  using Factory = std::function<ModelPtr(const class Config&)>;
  static ModelRegistry& instance();

  void register_model(const std::string& name, Factory factory);
  ModelPtr create(const std::string& name, const class Config& cfg) const;
  std::vector<std::string> registered_names() const;

 private:
  std::map<std::string, Factory> factories_;
};

/// 按配置中的 model_name 构造模型（工厂）。
ModelPtr make_model(const class Config& cfg);
/// 可用模型名列表。
std::vector<std::string> available_models();

}  // namespace quaddec
