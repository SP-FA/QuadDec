// =============================================================================
//  数据集实现：词表构建 / 样本读取 / batch 组装 / 数据集 loader
// =============================================================================
#include "quaddec/data/dataset.h"

#include "quaddec/data/transform.h"
#include "quaddec/utils/torch_io.h"

#include <algorithm>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <cctype>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace quaddec {

namespace {

std::string normalize_token(const std::string& s) {
  std::string out = s;
  std::replace(out.begin(), out.end(), '.', ' ');
  std::transform(out.begin(), out.end(), out.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  return out;
}

int64_t attr_id(const Vocab& v, const std::string& a) {
  auto it = v.attr.str2id.find(a);
  if (it == v.attr.str2id.end()) throw std::runtime_error("dataset: 未知属性 '" + a + "'");
  return it->second;
}
int64_t obj_id(const Vocab& v, const std::string& o) {
  auto it = v.obj.str2id.find(o);
  if (it == v.obj.str2id.end()) throw std::runtime_error("dataset: 未知对象 '" + o + "'");
  return it->second;
}
int64_t pair_id(const PairVocab& v, const std::string& a, const std::string& o) {
  auto it = v.str2id.find(Pair{a, o});
  if (it == v.str2id.end()) {
    throw std::runtime_error("dataset: 未知组合 (" + a + ", " + o + ")");
  }
  return it->second;
}

// 通用 metadata 解析：按数据集类型提取 image 路径。
// type: 0=C_GQA, 1=MIT_States, 2=UT_Zappos
void load_metadata_samples(const std::string& root, int type, const Vocab& vocab,
                           std::map<std::string, std::vector<Sample>>& out) {
  std::string meta_path =
      root + "/annotation/metadata_compositional-split-natural.t7";
  auto root_node = load_torch_file(meta_path);
  if (!root_node->is_list()) {
    throw std::runtime_error("dataset: metadata 不是列表: " + meta_path);
  }
  for (const auto& item : root_node->items) {
    if (!item->is_dict()) continue;
    auto attr_v = item->get("attr");
    auto obj_v = item->get("obj");
    auto set_v = item->get("set");
    auto img_v = item->get("image");
    if (!img_v) img_v = item->get("_image");
    if (!attr_v || !obj_v || !set_v || !img_v) continue;
    std::string a_raw = attr_v->as_string();
    std::string o_raw = obj_v->as_string();
    std::string a = normalize_token(a_raw);
    std::string o = normalize_token(o_raw);
    std::string split = set_v->as_string();
    if (split != "train" && split != "test" && split != "val") continue;
    if (!vocab.all_pair.set.count(Pair{a, o})) continue;
    std::string img_name = img_v->as_string();
    std::string rel_path;
    if (type == 1) {  // MIT-States: images/<attr> <obj>/<file>
      size_t slash = img_name.rfind('/');
      if (slash != std::string::npos) img_name = img_name.substr(slash + 1);
      rel_path = a_raw + " " + o_raw + "/" + img_name;
    } else {  // C-GQA / UT-Zappos: images/<image>
      rel_path = img_name;
    }
    out[split].push_back(Sample{rel_path, a, o});
  }
}

}  // namespace

// -----------------------------------------------------------------------------
//  BaseDataset
// -----------------------------------------------------------------------------
BaseDataset::BaseDataset(std::string root, std::string split, bool ow)
    : root_(std::move(root)), split_(std::move(split)), ow_(ow),
      img_dir_(root_ + "/images") {
  load_vocabulary();
  load_data_info();
}

void BaseDataset::load_data_info() {
  // 默认用内置的通用 metadata 解析逻辑（由子类决定数据集类型）
  load_metadata_samples(root_, 0, vocab_, data_info_);
}

std::vector<Sample>& BaseDataset::samples_mut(const std::string& split) {
  auto it = data_info_.find(split);
  if (it == data_info_.end()) throw std::runtime_error("dataset: 未知 split " + split);
  return it->second;
}

const std::vector<Sample>& BaseDataset::samples(const std::string& split) const {
  static const std::vector<Sample> empty;
  auto it = data_info_.find(split);
  return it == data_info_.end() ? empty : it->second;
}

size_t BaseDataset::size() const { return samples(split_).size(); }

void BaseDataset::load_vocabulary() {
  for (const std::string& split_name : {"train", "test", "val"}) {
    std::string path = root_ + "/annotation/" + split_name + "_pairs.txt";
    std::ifstream ifs(path);
    if (!ifs) throw std::runtime_error("dataset: 无法打开 " + path);
    std::set<Pair>* split_set = nullptr;
    if (split_name == "train") split_set = &vocab_.train_pair.set;
    else if (split_name == "test") split_set = &vocab_.test_pair;
    else split_set = &vocab_.val_pair;
    std::string line;
    while (std::getline(ifs, line)) {
      if (line.empty()) continue;
      std::istringstream ls(line);
      std::string a, o;
      if (!(ls >> a >> o)) continue;
      a = normalize_token(a);
      o = normalize_token(o);
      vocab_.attr.set.insert(a);
      vocab_.obj.set.insert(o);
      split_set->insert(Pair{a, o});
    }
  }
  if (ow_) {
    for (const auto& a : vocab_.attr.set) {
      for (const auto& o : vocab_.obj.set) {
        vocab_.all_pair.set.insert(Pair{a, o});
      }
    }
    vocab_.eval_pair = vocab_.all_pair.set;
  } else {
    vocab_.all_pair.set = vocab_.train_pair.set;
    vocab_.all_pair.set.insert(vocab_.test_pair.begin(), vocab_.test_pair.end());
    vocab_.all_pair.set.insert(vocab_.val_pair.begin(), vocab_.val_pair.end());
    // eval_pair = train_pair ∪ {split}_pair
    vocab_.eval_pair = vocab_.train_pair.set;
    const std::set<Pair>& split_pairs =
        (split_ == "train") ? vocab_.train_pair.set
        : (split_ == "test") ? vocab_.test_pair
                             : vocab_.val_pair;
    vocab_.eval_pair.insert(split_pairs.begin(), split_pairs.end());
  }
  // attr / obj 索引（按 sorted 顺序）
  for (auto* e : {&vocab_.attr, &vocab_.obj}) {
    e->id2str.assign(e->set.begin(), e->set.end());
    e->str2id.clear();
    for (size_t i = 0; i < e->id2str.size(); ++i) {
      e->str2id[e->id2str[i]] = static_cast<int64_t>(i);
    }
  }
  // all_pair / train_pair 索引（按 sorted pair 顺序）
  for (auto* e : {&vocab_.all_pair, &vocab_.train_pair}) {
    e->id2str.assign(e->set.begin(), e->set.end());
    e->str2id.clear();
    for (size_t i = 0; i < e->id2str.size(); ++i) {
      e->str2id[e->id2str[i]] = static_cast<int64_t>(i);
    }
  }
  auto build_id_pair = [&](const PairVocab& entry) {
    std::vector<int64_t> data;
    data.reserve(entry.id2str.size() * 2);
    for (const auto& p : entry.id2str) {
      data.push_back(attr_id(vocab_, p.first));
      data.push_back(obj_id(vocab_, p.second));
    }
    return torch::tensor(data, torch::dtype(torch::kLong)).view({-1, 2});
  };
  vocab_.all_id_pair = build_id_pair(vocab_.all_pair);
  vocab_.train_id_pair = build_id_pair(vocab_.train_pair);
}

void BaseDataset::build_eval_masks() {
  const auto& pairs = vocab_.all_pair.id2str;
  std::vector<uint8_t> close(pairs.size(), ow_ ? 1 : 0);
  std::vector<uint8_t> seen(pairs.size(), 0);
  for (size_t i = 0; i < pairs.size(); ++i) {
    if (!ow_) close[i] = vocab_.eval_pair.count(pairs[i]) ? 1 : 0;
    seen[i] = vocab_.train_pair.set.count(pairs[i]) ? 1 : 0;
  }
  close_mask = torch::tensor(close, torch::dtype(torch::kBool));
  seen_mask = torch::tensor(seen, torch::dtype(torch::kBool));
}

void BaseDataset::set_vocab_embeddings_impl(
    const torch::Tensor& t_a, const torch::Tensor& t_o,
    const torch::Tensor& t_c) {
  // t_c 按 all_pair 行序；train_pair 需要按 train_pair 行序重排
  const auto& train_pairs = vocab_.train_pair.id2str;
  std::vector<int64_t> ids;
  ids.reserve(train_pairs.size());
  for (const auto& p : train_pairs) {
    auto it = vocab_.all_pair.str2id.find(p);
    if (it == vocab_.all_pair.str2id.end()) {
      throw std::runtime_error("set_vocab_embeddings: train_pair 不在 all_pair 中");
    }
    ids.push_back(it->second);
  }
  auto idx = torch::tensor(ids, torch::dtype(torch::kLong)).to(t_c.device());
  auto t_c_train = t_c.index_select(0, idx);
  vocab_embed_train = {t_a, t_o, t_c_train};
}

// -----------------------------------------------------------------------------
//  DatasetLoader：具体数据集的 metadata 加载
// -----------------------------------------------------------------------------
class DatasetLoader : public BaseDataset {
 public:
  DatasetLoader(const std::string& root, const std::string& split, bool ow,
                int type, std::string name)
      : BaseDataset(root, split, ow), type_(type), name_(std::move(name)) {}
  std::string name() const override { return name_; }
  void load_data_info() override {
    load_metadata_samples(root_, type_, vocab_, data_info_);
  }
 protected:
  int type_ = 0;
  std::string name_;
};

// 训练数据集
class TrainDataset : public BaseDataset {
 public:
  TrainDataset(const std::string& root, const std::string& split, bool ow,
               int type, std::string name)
      : BaseDataset(root, split, ow), type_(type), name_(std::move(name)) {
    transform_ = std::make_unique<ImageTransform>(true);
  }
  std::string name() const override { return name_; }
  bool is_train() const override { return true; }
  void load_data_info() override {
    load_metadata_samples(root_, type_, vocab_, data_info_);
  }
  Batch make_batch(const std::vector<size_t>& indices) const override;
  DatasetLabels all_labels() const override;
  void set_vocab_embeddings(const torch::Tensor& t_a, const torch::Tensor& t_o,
                            const torch::Tensor& t_c) override {
    set_vocab_embeddings_impl(t_a, t_o, t_c);
  }
 private:
  int type_ = 0;
  std::string name_;
};

// 评估数据集
class EvalDataset : public BaseDataset {
 public:
  EvalDataset(const std::string& root, const std::string& split, bool ow,
              int type, std::string name)
      : BaseDataset(root, split, ow), type_(type), name_(std::move(name)) {
    transform_ = std::make_unique<ImageTransform>(false);
    build_eval_masks();
  }
  std::string name() const override { return name_; }
  bool is_train() const override { return false; }
  void load_data_info() override {
    load_metadata_samples(root_, type_, vocab_, data_info_);
  }
  Batch make_batch(const std::vector<size_t>& indices) const override;
  void set_vocab_embeddings(const torch::Tensor& t_a, const torch::Tensor& t_o,
                            const torch::Tensor& t_c) override {
    vocab_embed_all = {t_a, t_o, t_c};
  }
 private:
  int type_ = 0;
  std::string name_;
};

// -----------------------------------------------------------------------------
//  batch 组装（图像变换 + label）
// -----------------------------------------------------------------------------
Batch TrainDataset::make_batch(const std::vector<size_t>& indices) const {
  const auto& data = samples(split_);
  const size_t B = indices.size();
  std::vector<torch::Tensor> imgs(B);
  std::vector<int64_t> a(B), o(B), p(B);
  Batch batch;
  batch.image_paths.resize(B);
  for (size_t i = 0; i < B; ++i) {
    const Sample& s = data[indices[i]];
    batch.image_paths[i] = img_dir_ + "/" + s.path;
    a[i] = attr_id(vocab_, s.attr);
    o[i] = obj_id(vocab_, s.obj);
    p[i] = pair_id(vocab_.train_pair, s.attr, s.obj);
  }
  // 图像解码/增强按 batch 并行（每线程独立 ImageTransform，随机种子不同）
#ifdef _OPENMP
  #pragma omp parallel for schedule(dynamic)
#endif
  for (int64_t i = 0; i < static_cast<int64_t>(B); ++i) {
    RawImage raw = decode_image_file(batch.image_paths[i]);
    ImageTransform tf(true);
    tf.set_seed(static_cast<uint64_t>(indices[i]) * 2654435761ULL + 17);
    imgs[i] = tf(raw);
  }
  batch.image = torch::stack(imgs, 0);
  batch.attr_label = torch::tensor(a, torch::dtype(torch::kLong));
  batch.obj_label = torch::tensor(o, torch::dtype(torch::kLong));
  batch.pair_label = torch::tensor(p, torch::dtype(torch::kLong));
  return batch;
}

DatasetLabels TrainDataset::all_labels() const {
  const auto& data = samples(split_);
  DatasetLabels out;
  out.attr_label.resize(data.size());
  out.obj_label.resize(data.size());
  out.pair_label.resize(data.size());
  for (size_t i = 0; i < data.size(); ++i) {
    out.attr_label[i] = attr_id(vocab_, data[i].attr);
    out.obj_label[i] = obj_id(vocab_, data[i].obj);
    out.pair_label[i] = pair_id(vocab_.train_pair, data[i].attr, data[i].obj);
  }
  return out;
}

Batch EvalDataset::make_batch(const std::vector<size_t>& indices) const {
  const auto& data = samples(split_);
  const size_t B = indices.size();
  std::vector<torch::Tensor> imgs(B);
  std::vector<int64_t> a(B), o(B), p(B);
  Batch batch;
  batch.image_paths.resize(B);
  for (size_t i = 0; i < B; ++i) {
    const Sample& s = data[indices[i]];
    batch.image_paths[i] = img_dir_ + "/" + s.path;
    a[i] = attr_id(vocab_, s.attr);
    o[i] = obj_id(vocab_, s.obj);
    p[i] = pair_id(vocab_.all_pair, s.attr, s.obj);
  }
#ifdef _OPENMP
  #pragma omp parallel for schedule(dynamic)
#endif
  for (int64_t i = 0; i < static_cast<int64_t>(B); ++i) {
    RawImage raw = decode_image_file(batch.image_paths[i]);
    ImageTransform tf(false);
    imgs[i] = tf(raw);
  }
  batch.image = torch::stack(imgs, 0);
  batch.attr_label = torch::tensor(a, torch::dtype(torch::kLong));
  batch.obj_label = torch::tensor(o, torch::dtype(torch::kLong));
  batch.pair_label = torch::tensor(p, torch::dtype(torch::kLong));
  return batch;
}

// -----------------------------------------------------------------------------
//  工厂与工具
// -----------------------------------------------------------------------------
std::pair<DatasetPtr, DatasetPtr> make_dataset(
    const std::string& dataset_name,
    const std::string& root,
    const std::string& train_split,
    const std::string& eval_split,
    bool ow) {
  int type = 0;
  if (dataset_name == "C_GQA") type = 0;
  else if (dataset_name == "MIT_States") type = 1;
  else if (dataset_name == "UT_Zappos") type = 2;
  else throw std::runtime_error("make_dataset: 未知数据集 '" + dataset_name + "'");

  auto train_ds = std::make_shared<TrainDataset>(root, train_split, ow, type, dataset_name);
  auto eval_ds = std::make_shared<EvalDataset>(root, eval_split, ow, type, dataset_name);

  // 把 eval 数据集的词表共享给 train（两者词表应一致，以 eval 为准）
  // 同时把训练集 vocab_embed_train 的 t_c 按 train_pair 行序从 all_pair 映射
  return {train_ds, eval_ds};
}

std::vector<int64_t> build_attr_type_ids(
    const std::vector<std::string>& attr_names,
    const std::vector<std::string>& type_names,
    const std::string& type_map_path) {
  // 轻量 JSON 解析：读取扁平对象 {"attr": "type", ...}
  std::ifstream ifs(type_map_path);
  if (!ifs) throw std::runtime_error("build_attr_type_ids: 无法打开 " + type_map_path);
  std::ostringstream os;
  os << ifs.rdbuf();
  std::string text = os.str();

  std::map<std::string, std::string> type_map;
  size_t pos = 0;
  auto skip_ws = [&]() {
    while (pos < text.size() && std::isspace(static_cast<unsigned char>(text[pos]))) ++pos;
  };
  auto parse_string = [&]() -> std::string {
    skip_ws();
    if (pos >= text.size() || text[pos] != '"') {
      throw std::runtime_error("build_attr_type_ids: JSON 解析错误");
    }
    ++pos;
    std::string out;
    while (pos < text.size() && text[pos] != '"') {
      if (text[pos] == '\\' && pos + 1 < text.size()) {
        ++pos;
      }
      out.push_back(text[pos++]);
    }
    if (pos < text.size()) ++pos;  // 跳过结尾引号
    return out;
  };
  while (true) {
    skip_ws();
    if (pos >= text.size() || text[pos] == '}') break;
    if (text[pos] == ',') { ++pos; continue; }
    std::string k = parse_string();
    skip_ws();
    if (pos >= text.size() || text[pos] != ':') {
      throw std::runtime_error("build_attr_type_ids: JSON 解析错误（缺少 :）");
    }
    ++pos;
    std::string v = parse_string();
    type_map[k] = v;
  }
  std::map<std::string, int64_t> type_to_id;
  for (size_t i = 0; i < type_names.size(); ++i) type_to_id[type_names[i]] = static_cast<int64_t>(i);

  std::vector<int64_t> labels;
  labels.reserve(attr_names.size());
  for (const auto& name : attr_names) {
    auto it = type_map.find(name);
    if (it == type_map.end()) {
      throw std::runtime_error("build_attr_type_ids: 属性 '" + name + "' 不在 type map 中");
    }
    auto it2 = type_to_id.find(it->second);
    if (it2 == type_to_id.end()) {
      throw std::runtime_error("build_attr_type_ids: 未知类型 '" + it->second + "'");
    }
    labels.push_back(it2->second);
  }
  return labels;
}

}  // namespace quaddec
