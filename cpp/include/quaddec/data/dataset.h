// =============================================================================
//  数据集模块（对应 Python dataset/base_dataset.py + dataset/*/loader.py）
//
//  Vocabulary 中 attr / obj 以字符串为键；pair 以 (attr, obj) 二元组为键
//  （与 Python 的 tuple 键一致），排序规则与 Python sorted() 相同（字典序），
//  保证 label 编号、评估指标与 checkpoint 兼容。
// =============================================================================
#pragma once

#include <torch/torch.h>
#include <cstdint>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace quaddec {

using Pair = std::pair<std::string, std::string>;

struct StringVocab {
  std::set<std::string> set;
  std::map<std::string, int64_t> str2id;
  std::vector<std::string> id2str;
};

struct PairVocab {
  std::set<Pair> set;
  std::map<Pair, int64_t> str2id;
  std::vector<Pair> id2str;
};

struct Vocab {
  StringVocab attr;
  StringVocab obj;
  PairVocab all_pair;
  PairVocab train_pair;
  std::set<Pair> eval_pair;  // 闭世界：train ∪ eval_split；开世界：全部 pair
  std::set<Pair> test_pair;
  std::set<Pair> val_pair;
  torch::Tensor all_id_pair;    // [K_p, 2] long，行序与 all_pair.id2str 一致
  torch::Tensor train_id_pair;  // [K_train, 2] long，行序与 train_pair.id2str 一致

  size_t num_attrs() const { return attr.id2str.size(); }
  size_t num_objs() const { return obj.id2str.size(); }
  size_t num_all_pairs() const { return all_pair.id2str.size(); }
  size_t num_train_pairs() const { return train_pair.id2str.size(); }
};

struct Sample {
  std::string path;
  std::string attr;
  std::string obj;
};

struct Batch {
  torch::Tensor image;       // [B, 3, 224, 224] float32
  torch::Tensor attr_label;  // [B] long
  torch::Tensor obj_label;   // [B] long
  torch::Tensor pair_label;  // [B] long
  std::vector<std::string> image_paths;
};

struct DatasetLabels {
  std::vector<int64_t> attr_label;
  std::vector<int64_t> obj_label;
  std::vector<int64_t> pair_label;
};

class ImageTransform;

class BaseDataset {
 public:
  BaseDataset(std::string root, std::string split, bool ow);
  virtual ~BaseDataset() = default;

  /// 加载数据集特有的 data_info（metadata）。
  virtual void load_data_info() = 0;
  /// 加载词表（pairs txt 文件），子类一般无需覆写。
  virtual void load_vocabulary();

  virtual std::string name() const = 0;

  const std::string& split() const { return split_; }
  const std::string& root() const { return root_; }
  bool is_open_world() const { return ow_; }
  const Vocab& vocab() const { return vocab_; }
  Vocab& vocab_mut() { return vocab_; }
  std::vector<Sample>& samples_mut(const std::string& split);
  const std::vector<Sample>& samples(const std::string& split) const;
  size_t size() const;

  /// 设置词表文本嵌入（供损失/评估使用）。
  virtual void set_vocab_embeddings(const torch::Tensor& t_a,
                                    const torch::Tensor& t_o,
                                    const torch::Tensor& t_c) = 0;

  virtual bool is_train() const = 0;

  /// 构建一个 batch（含图像变换）。
  virtual Batch make_batch(const std::vector<size_t>& indices) const = 0;

  /// 全量标签（用于 Logit-Adjusted CE 频率统计，按 data_info 顺序）。
  virtual DatasetLabels all_labels() const { return {}; }

  /// 设置词表文本嵌入：all_pair 行序的 t_c 由外部提供，基类负责按
  /// train_pair 行序重排（与 Python BaseTrainDataset.set_vocab_embeddings 一致）。
  void set_vocab_embeddings_impl(const torch::Tensor& t_a, const torch::Tensor& t_o,
                                 const torch::Tensor& t_c);

  /// 评估相关 mask。
  torch::Tensor close_mask;
  torch::Tensor seen_mask;

  // 词表文本嵌入。train 为按 train_pair 行序；all 为按 all_pair 行序。
  std::vector<torch::Tensor> vocab_embed_train;
  std::vector<torch::Tensor> vocab_embed_all;

 protected:
  void build_eval_masks();

  std::string root_;
  std::string split_;
  bool ow_ = false;
  std::string img_dir_;
  Vocab vocab_;
  std::map<std::string, std::vector<Sample>> data_info_;
  mutable std::unique_ptr<ImageTransform> transform_;
};

using DatasetPtr = std::shared_ptr<BaseDataset>;

std::pair<DatasetPtr, DatasetPtr> make_dataset(
    const std::string& dataset_name,
    const std::string& root,
    const std::string& train_split,
    const std::string& eval_split,
    bool ow);

/// 从 JSON 文件读取 attribute -> type 映射并转为 id 列表（对应 utils/attr_types.py）。
std::vector<int64_t> build_attr_type_ids(
    const std::vector<std::string>& attr_names,
    const std::vector<std::string>& type_names,
    const std::string& type_map_path);

}  // namespace quaddec
