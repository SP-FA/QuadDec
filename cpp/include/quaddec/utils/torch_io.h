// =============================================================================
//  PyTorch 序列化格式读写（与 Python torch.save / torch.load 兼容）
//
//  读取支持两种格式：
//    1. Linux torch.save 的 zip 归档（data.pkl + data/N 张量记录）
//    2. torch::pickle_save 生成的纯 pickle 流
//  写出使用 torch::pickle_save（生成的文件可被 Python torch.load 直接读取）。
// =============================================================================
#pragma once

#include <torch/torch.h>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace quaddec {

/// 通用反序列化值节点（与 Python pickle 对象树对应）。
struct PickleValue;
using PicklePtr = std::shared_ptr<PickleValue>;

struct PickleValue {
  enum class Kind { None, Bool, Int, Float, String, List, Tuple, Dict, Tensor, Storage, Global };
  Kind kind = Kind::None;
  bool b = false;
  int64_t i = 0;
  double f = 0.0;
  std::string s;
  std::vector<PicklePtr> items;                        // List / Tuple
  std::vector<std::pair<PicklePtr, PicklePtr>> pairs;  // Dict（保持插入顺序）
  torch::Tensor tensor;
  // Storage 类型专用（存储引用，由 _rebuild_tensor_v2 消费）
  std::string storage_dtype;
  std::string storage_key;
  std::string storage_location;
  int64_t storage_numel = 0;
  std::string global_module;  // Kind::Global 的模块名
  std::string global_name;    // Kind::Global 的类/函数名

  bool is_none() const { return kind == Kind::None; }
  bool is_dict() const { return kind == Kind::Dict; }
  bool is_list() const { return kind == Kind::List || kind == Kind::Tuple; }
  bool is_tensor() const { return kind == Kind::Tensor; }
  bool is_string() const { return kind == Kind::String; }
  bool is_int() const { return kind == Kind::Int; }

  /// 字符串 key 的字典查找；不存在时返回 nullptr。
  PicklePtr get(const std::string& key) const;
  /// 字典必须存在该 key，否则抛出 std::runtime_error。
  const PicklePtr& at(const std::string& key) const;

  std::string as_string() const;
  int64_t as_int() const;
  double as_number() const;
  bool as_bool() const;
  torch::Tensor as_tensor() const;
};

/// 从文件读取 Torch pickle（自动识别 zip 归档与纯 pickle 流）。
PicklePtr load_torch_file(const std::string& path);

/// 写出为 Python torch.load 兼容的文件。
void save_torch_file(const std::string& path, const PicklePtr& root);

/// 便捷构造器。
PicklePtr pick_dict();
PicklePtr pick_list();
PicklePtr pick_string(const std::string& s);
PicklePtr pick_int(int64_t x);
PicklePtr pick_float(double x);
PicklePtr pick_bool(bool x);
PicklePtr pick_tensor(const torch::Tensor& t);

}  // namespace quaddec
