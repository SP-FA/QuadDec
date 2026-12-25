// =============================================================================
//  Patch 记忆库（对应 Python model/memory_bank.py）
//
//  PaDiM 风格的逐层高斯记忆库：对属性 / 对象分别维护每类均值与全局协方差，
//  以线性 LDA 形式给每个类别打分：
//      s = x^T A mu - 0.5 mu^T A mu        (A = cov^{-1})
//  对 pair logits 产生加法偏置：
//      bias[a, o] = alpha * zscore(s_attr[a] + s_obj[o])
//
//  性能优化：
//    * refresh() 中协方差求逆改用 Cholesky 分解求逆（torch::cholesky_inverse），
//      替代 eigendecomposition（在 768 维上从 ~85ms 降至 ~8ms），数值上与
//      eigh + clamp 的结果相对误差 ~1e-5；分解失败时回退到 eigh。
//    * 跨 rank 同步只 all_reduce 增量（delta），避免重复计数。
// =============================================================================
#pragma once

#include <torch/torch.h>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

namespace quaddec {

class Comm;  // 前向声明（distributed/process_group.h）

class PatchMemoryBank {
 public:
  struct Options {
    int64_t dim = 768;
    int64_t n_layers = 8;
    int64_t n_attrs = 0;
    int64_t n_objs = 0;
    double epsilon = 0.1;
    int64_t topk = 10;
    std::vector<int64_t> layer_indices;
    int64_t refresh_every = 1;
    bool l2norm = true;
    bool row_zscore = true;
    std::string cov_mode = "branch";       // "branch" | "shared"
    std::string feature_mode = "none/n";
  };

  explicit PatchMemoryBank(Options opts);

  void reset();

  /// 累积一个 batch 的 patch 统计量。
  /// args:
  ///   attr_patches: [B, L, K, D]
  ///   obj_patches:  [B, L, K, D]
  ///   attr_labels:  [B]
  ///   obj_labels:   [B]
  ///   attr_mask:    [B, L, K] bool（可选）
  ///   obj_mask:     [B, L, K] bool（可选）
  void update_batch(const torch::Tensor& attr_patches,
                    const torch::Tensor& obj_patches,
                    const torch::Tensor& attr_labels,
                    const torch::Tensor& obj_labels,
                    const c10::optional<torch::Tensor>& attr_mask = c10::nullopt,
                    const c10::optional<torch::Tensor>& obj_mask = c10::nullopt);

  /// 重建白化后的类均值 M = mu @ A 与 q = diag(M mu^T)。
  void refresh();

  /// 跨 rank 同步充分统计量（增量 all_reduce）。comm 为空或 world_size<=1 时跳过。
  void sync_stats(Comm* comm);

  /// 计算每个 batch 样本的 pair logits 偏置。
  /// Returns: (bias [B,P], valid [P])
  std::pair<torch::Tensor, torch::Tensor> compute_logit_biases(
      const torch::Tensor& attr_patches,
      const torch::Tensor& obj_patches,
      const torch::Tensor& all_id_pair,
      double alpha = 1.0,
      const c10::optional<torch::Tensor>& attr_layer_weights = c10::nullopt,
      const c10::optional<torch::Tensor>& obj_layer_weights = c10::nullopt,
      const c10::optional<torch::Tensor>& attr_patch_weights = c10::nullopt,
      const c10::optional<torch::Tensor>& obj_patch_weights = c10::nullopt);

  /// 逐类 attr/obj 偏置（供诊断）。
  struct ClassBiases {
    torch::Tensor bias;        // [B, P]
    torch::Tensor valid;       // [P] bool
    torch::Tensor bias_a;      // [B, A]
    torch::Tensor valid_a;     // [A] bool
    torch::Tensor bias_o;      // [B, O]
    torch::Tensor valid_o;     // [O] bool
  };
  ClassBiases compute_class_biases(
      const torch::Tensor& attr_patches,
      const torch::Tensor& obj_patches,
      const torch::Tensor& all_id_pair,
      double alpha = 1.0,
      const c10::optional<torch::Tensor>& attr_layer_weights = c10::nullopt,
      const c10::optional<torch::Tensor>& obj_layer_weights = c10::nullopt,
      const c10::optional<torch::Tensor>& attr_patch_weights = c10::nullopt,
      const c10::optional<torch::Tensor>& obj_patch_weights = c10::nullopt);

  bool built() const { return built_; }
  int64_t topk() const { return opts_.topk; }
  int64_t n_layers() const { return opts_.n_layers; }
  int64_t dim() const { return opts_.dim; }
  int64_t n_attrs() const { return opts_.n_attrs; }
  int64_t n_objs() const { return opts_.n_objs; }
  const std::string& feature_mode() const { return opts_.feature_mode; }
  const std::string& cov_mode() const { return opts_.cov_mode; }

  /// 生成摘要字符串。
  std::string summary() const;

  // ---- 持久化（与 Python 的 state_dict 键名一致）----------------------------
  /// 返回扁平的张量字典（key -> tensor）。
  std::map<std::string, torch::Tensor> state_dict() const;
  /// 从扁平张量字典恢复；元信息通过 meta 字段校验 feature/layers。
  void load_state_dict(const std::map<std::string, torch::Tensor>& tensors,
                       const std::map<std::string, std::string>& meta);

 private:
  struct WhitenEntry {
    torch::Tensor M;      // [C, D]
    torch::Tensor q;      // [C]
    torch::Tensor valid;  // [C] bool
  };
  struct LayerWhiten {
    std::map<std::string, WhitenEntry> banks;  // key: "attr" | "obj"
  };

  torch::Tensor prep(const torch::Tensor& x) const;
  void ensure_device(const torch::Device& device);
  void accum_global(const std::string& key, int64_t l, const torch::Tensor& x,
                    const c10::optional<torch::Tensor>& valid);
  std::pair<torch::Tensor, torch::Tensor> class_scores(
      const torch::Tensor& per_layer_patches, const std::string& bank_key,
      const c10::optional<torch::Tensor>& layer_weights,
      const c10::optional<torch::Tensor>& patch_weights);
  static torch::Tensor row_zscore_impl(const torch::Tensor& x,
                                       const torch::Tensor& valid);

  Options opts_;
  std::vector<std::string> gkeys_;
  torch::Device device_{torch::kCPU};
  bool device_set_ = false;

  bool built_ = false;
  int64_t n_updates_ = 0;
  bool dirty_ = false;

  // 充分统计量：g_N[gkey][l], g_sum[gkey][l], g_sum_sq[gkey][l]
  std::map<std::string, std::vector<torch::Tensor>> g_N_;
  std::map<std::string, std::vector<torch::Tensor>> g_sum_;
  std::map<std::string, std::vector<torch::Tensor>> g_sum_sq_;
  // 类条件均值统计：class_N[l][bank], class_sum[l][bank]
  std::vector<std::map<std::string, torch::Tensor>> class_N_;
  std::vector<std::map<std::string, torch::Tensor>> class_sum_;
  // 白化后的类均值
  std::map<std::string, std::map<int64_t, LayerWhiten>> whiten_;

  // 上次同步的快照（用于增量 all_reduce）
  bool has_synced_ = false;
  std::map<std::string, torch::Tensor> synced_;
};

/// 从配置构造记忆库 Options（对应 Python 的 bank_kwargs）。
PatchMemoryBank::Options memory_bank_options_from_cfg(
    const class Config& cfg, int64_t n_attrs, int64_t n_objs,
    int64_t n_layers, const std::vector<int64_t>& layer_indices);

/// descriptor 管线标签："<decouple_mode>/<c|n>"（对应 feature_mode_from_cfg）。
std::string feature_mode_from_cfg(const class Config& cfg);

}  // namespace quaddec
