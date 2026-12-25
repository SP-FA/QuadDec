// =============================================================================
//  PyTorch pickle 读写实现
//
//  读取实现：按 Python pickle 协议实现精简栈式解析器，覆盖 torch.save 输出
//  的操作码与全局类型：
//      * collections.OrderedDict           -> 有序字典
//      * torch._utils._rebuild_tensor_v2   -> Tensor（从 zip 记录恢复）
//      * BINPERSID + torch.<Dtype>Storage  -> Storage 引用
//      * 基础容器 list/tuple/dict 与标量 str/int/float/bool/None
//  这样可兼容 Python 训练的 checkpoint（含 OrderedDict state_dict）。
// =============================================================================
#include "quaddec/utils/torch_io.h"

#include <caffe2/serialize/inline_container.h>
#include <torch/csrc/jit/serialization/pickle.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <unordered_map>

namespace quaddec {

// -----------------------------------------------------------------------------
//  PickleValue 成员
// -----------------------------------------------------------------------------
PicklePtr PickleValue::get(const std::string& key) const {
  if (kind != Kind::Dict) return nullptr;
  for (const auto& kv : pairs) {
    if (kv.first && kv.first->kind == Kind::String && kv.first->s == key) {
      return kv.second;
    }
  }
  return nullptr;
}

const PicklePtr& PickleValue::at(const std::string& key) const {
  if (kind != Kind::Dict) {
    throw std::runtime_error("PickleValue: 需要 dict 才能按 key 访问");
  }
  for (const auto& kv : pairs) {
    if (kv.first && kv.first->kind == Kind::String && kv.first->s == key) {
      return kv.second;
    }
  }
  throw std::runtime_error("PickleValue: key 不存在 '" + key + "'");
}

std::string PickleValue::as_string() const {
  if (kind != Kind::String) throw std::runtime_error("PickleValue: 不是字符串");
  return s;
}

int64_t PickleValue::as_int() const {
  if (kind == Kind::Int) return i;
  if (kind == Kind::Bool) return b ? 1 : 0;
  throw std::runtime_error("PickleValue: 不是整数");
}

double PickleValue::as_number() const {
  if (kind == Kind::Float) return f;
  if (kind == Kind::Int) return static_cast<double>(i);
  throw std::runtime_error("PickleValue: 不是数值");
}

bool PickleValue::as_bool() const {
  if (kind == Kind::Bool) return b;
  if (kind == Kind::Int) return i != 0;
  throw std::runtime_error("PickleValue: 不是布尔值");
}

torch::Tensor PickleValue::as_tensor() const {
  if (kind != Kind::Tensor) throw std::runtime_error("PickleValue: 不是张量");
  return tensor;
}

// -----------------------------------------------------------------------------
//  便捷构造器
// -----------------------------------------------------------------------------
PicklePtr pick_dict() {
  auto v = std::make_shared<PickleValue>();
  v->kind = PickleValue::Kind::Dict;
  return v;
}
PicklePtr pick_list() {
  auto v = std::make_shared<PickleValue>();
  v->kind = PickleValue::Kind::List;
  return v;
}
PicklePtr pick_string(const std::string& s) {
  auto v = std::make_shared<PickleValue>();
  v->kind = PickleValue::Kind::String;
  v->s = s;
  return v;
}
PicklePtr pick_int(int64_t x) {
  auto v = std::make_shared<PickleValue>();
  v->kind = PickleValue::Kind::Int;
  v->i = x;
  return v;
}
PicklePtr pick_float(double x) {
  auto v = std::make_shared<PickleValue>();
  v->kind = PickleValue::Kind::Float;
  v->f = x;
  return v;
}
PicklePtr pick_bool(bool x) {
  auto v = std::make_shared<PickleValue>();
  v->kind = PickleValue::Kind::Bool;
  v->b = x;
  return v;
}
PicklePtr pick_tensor(const torch::Tensor& t) {
  auto v = std::make_shared<PickleValue>();
  v->kind = PickleValue::Kind::Tensor;
  v->tensor = t;
  return v;
}

// -----------------------------------------------------------------------------
//  内部：pickle 解析器
// -----------------------------------------------------------------------------
namespace {

torch::ScalarType storage_scalar_type(const std::string& name) {
  if (name == "FloatStorage") return torch::kFloat32;
  if (name == "DoubleStorage") return torch::kFloat64;
  if (name == "HalfStorage") return torch::kFloat16;
  if (name == "BFloat16Storage") return torch::kBFloat16;
  if (name == "LongStorage") return torch::kInt64;
  if (name == "IntStorage") return torch::kInt32;
  if (name == "ShortStorage") return torch::kInt16;
  if (name == "CharStorage" || name == "ByteStorage") return torch::kUInt8;
  if (name == "BoolStorage") return torch::kBool;
  throw std::runtime_error("torch_io: 不支持的存储类型 " + name);
}

class PickleParser {
 public:
  PickleParser(std::vector<uint8_t> data,
               caffe2::serialize::PyTorchStreamReader& reader,
               std::string prefix)
      : data_(std::move(data)), reader_(reader), prefix_(std::move(prefix)) {}

  PicklePtr parse() {
    while (pos_ < data_.size()) {
      uint8_t op = read_u8();
      switch (op) {
        case 0x80: read_u8(); break;                       // PROTO
        case 0x95: read_u64(); break;                      // FRAME
        case 0x7d: push(pick_dict()); break;               // EMPTY_DICT
        case 0x5d: push(pick_list()); break;               // EMPTY_LIST
        case 0x29: push(make_tuple({})); break;            // EMPTY_TUPLE
        case 0x28: stack_.push_back(Item{Item::Kind::Mark, nullptr}); break;  // MARK
        case 0x2e: return pop_item_value();                // STOP
        case 0x30: stack_.pop_back(); break;               // POP
        case 0x31: stack_.push_back(stack_.back()); break; // DUP
        case 0x58: {                                       // BINUNICODE
          uint32_t n = read_u32();
          push(pick_string(read_bytes(n)));
          break;
        }
        case 0x8c: push(pick_string(read_bytes(read_u8()))); break;  // SHORT_BINUNICODE
        case 0x55: {                                       // SHORT_BINSTRING
          uint8_t n = read_u8();
          push(pick_string(read_bytes(n)));
          break;
        }
        case 0x43: push(pick_string(read_bytes(read_u8()))); break;  // SHORT_BINBYTES
        case 0x42: push(pick_string(read_bytes(read_u32()))); break; // BINBYTES
        case 0x4a: {                                       // BININT
          int32_t v;
          std::memcpy(&v, data_.data() + pos_, 4);
          pos_ += 4;
          push(pick_int(v));
          break;
        }
        case 0x4b: push(pick_int(static_cast<int64_t>(read_u8()))); break;  // BININT1
        case 0x4d: {                                       // BININT2
          uint16_t v;
          std::memcpy(&v, data_.data() + pos_, 2);
          pos_ += 2;
          push(pick_int(static_cast<int64_t>(v)));
          break;
        }
        case 0x8a: {                                       // LONG1
          uint8_t n = read_u8();
          push(pick_int(read_long(n)));
          break;
        }
        case 0x8b: {                                       // LONG4
          uint32_t n = read_u32();
          push(pick_int(read_long(n)));
          break;
        }
        case 0x47: {                                       // BINFLOAT（大端）
          uint8_t buf[8];
          std::memcpy(buf, data_.data() + pos_, 8);
          pos_ += 8;
          uint64_t bits = 0;
          for (int k = 0; k < 8; ++k) bits = (bits << 8) | buf[k];
          double d;
          std::memcpy(&d, &bits, 8);
          push(pick_float(d));
          break;
        }
        case 0x46: push(pick_float(std::stod(read_line()))); break;  // FLOAT
        case 0x49: {                                       // INT
          std::string s = read_line();
          if (s == "01") push(pick_bool(true));
          else if (s == "00") push(pick_bool(false));
          else push(pick_int(std::stoll(s)));
          break;
        }
        case 0x4e: push(std::make_shared<PickleValue>()); break;  // NONE
        case 0x88: push(pick_bool(true)); break;           // NEWTRUE
        case 0x89: push(pick_bool(false)); break;          // NEWFALSE
        case 0x71: memo_[read_u8()] = stack_.back(); break;  // BINPUT
        case 0x72: memo_[read_u32()] = stack_.back(); break; // LONG_BINPUT
        case 0x70: memo_[static_cast<uint32_t>(std::stoul(read_line()))] = stack_.back(); break;  // PUT
        case 0x68: stack_.push_back(get_memo(read_u8())); break;  // BINGET
        case 0x6a: stack_.push_back(get_memo(read_u32())); break; // LONG_BINGET
        case 0x67: stack_.push_back(get_memo(static_cast<uint32_t>(std::stoul(read_line())))); break;  // GET
        case 0x63: {                                       // GLOBAL
          std::string module = read_line();
          std::string name = read_line();
          push(global_value(module, name));
          break;
        }
        case 0x93: {                                       // STACK_GLOBAL
          auto name = pop_string();
          auto module = pop_string();
          push(global_value(module, name));
          break;
        }
        case 0x51: {                                       // BINPERSID
          auto pid = pop_value();
          push(persistent_load(pid));
          break;
        }
        case 0x74: {                                       // TUPLE
          auto items = pop_mark();
          push(make_tuple(std::move(items)));
          break;
        }
        case 0x85: {                                       // TUPLE1
          auto a = pop_value();
          push(make_tuple({a}));
          break;
        }
        case 0x86: {                                       // TUPLE2
          auto b = pop_value();
          auto a = pop_value();
          push(make_tuple({a, b}));
          break;
        }
        case 0x87: {                                       // TUPLE3
          auto c = pop_value();
          auto b = pop_value();
          auto a = pop_value();
          push(make_tuple({a, b, c}));
          break;
        }
        case 0x6c: {                                       // LIST
          auto items = pop_mark();
          auto l = pick_list();
          l->items = std::move(items);
          push(l);
          break;
        }
        case 0x61: {                                       // APPEND
          auto v = pop_value();
          stack_.back().value->items.push_back(v);
          break;
        }
        case 0x65: {                                       // APPENDS
          auto items = pop_mark();
          auto& l = stack_.back().value;
          for (auto& it : items) l->items.push_back(it);
          break;
        }
        case 0x64: {                                       // DICT
          auto items = pop_mark();
          auto d = pick_dict();
          for (size_t k = 0; k + 1 < items.size(); k += 2) {
            d->pairs.emplace_back(items[k], items[k + 1]);
          }
          push(d);
          break;
        }
        case 0x73: {                                       // SETITEM
          auto v = pop_value();
          auto k = pop_value();
          stack_.back().value->pairs.emplace_back(k, v);
          break;
        }
        case 0x75: {                                       // SETITEMS
          auto items = pop_mark();
          auto& d = stack_.back().value;
          for (size_t k = 0; k + 1 < items.size(); k += 2) {
            d->pairs.emplace_back(items[k], items[k + 1]);
          }
          break;
        }
        case 0x52: {                                       // REDUCE
          auto args = pop_value();
          auto callable = pop_value();
          push(apply_callable(callable, args));
          break;
        }
        case 0x81: {                                       // NEWOBJ
          auto args = pop_value();
          auto cls = pop_value();
          push(apply_callable(cls, args));
          break;
        }
        case 0x62: {                                       // BUILD
          pop_value();
          break;
        }
        default:
          throw std::runtime_error("torch_io: 不支持的 pickle 操作码 0x" +
                                   hex_byte(op));
      }
    }
    if (stack_.empty()) throw std::runtime_error("torch_io: pickle 流为空");
    return pop_item_value();
  }

 private:
  struct Item {
    enum class Kind { Value, Mark };
    Kind kind;
    PicklePtr value;
  };

  void push(PicklePtr v) { stack_.push_back(Item{Item::Kind::Value, std::move(v)}); }

  PicklePtr pop_value() {
    auto v = pop_item_value();
    return v;
  }

  PicklePtr pop_item_value() {
    if (stack_.empty()) throw std::runtime_error("torch_io: pickle 栈下溢");
    Item it = stack_.back();
    stack_.pop_back();
    if (it.kind == Item::Kind::Mark || !it.value) {
      return std::make_shared<PickleValue>();
    }
    return it.value;
  }

  std::vector<PicklePtr> pop_mark() {
    std::vector<PicklePtr> items;
    while (!stack_.empty() && stack_.back().kind != Item::Kind::Mark) {
      items.push_back(stack_.back().value ? stack_.back().value
                                          : std::make_shared<PickleValue>());
      stack_.pop_back();
    }
    if (!stack_.empty()) stack_.pop_back();
    std::reverse(items.begin(), items.end());
    return items;
  }

  Item get_memo(uint32_t idx) {
    auto it = memo_.find(idx);
    if (it == memo_.end()) throw std::runtime_error("torch_io: 缺少 memo 项");
    return it->second;
  }

  std::string pop_string() {
    auto v = pop_value();
    if (v->kind == PickleValue::Kind::Global) return v->global_name;
    if (v->kind == PickleValue::Kind::String) return v->s;
    throw std::runtime_error("torch_io: 期望字符串");
  }

  static PicklePtr make_tuple(std::vector<PicklePtr> items) {
    auto t = std::make_shared<PickleValue>();
    t->kind = PickleValue::Kind::Tuple;
    t->items = std::move(items);
    return t;
  }

  static PicklePtr global_value(const std::string& module, const std::string& name) {
    auto v = std::make_shared<PickleValue>();
    v->kind = PickleValue::Kind::Global;
    v->global_module = module;
    v->global_name = name;
    return v;
  }

  PicklePtr persistent_load(const PicklePtr& pid) {
    // pid = ('storage', <Global DtypeStorage>, key, location, numel)
    auto out = std::make_shared<PickleValue>();
    out->kind = PickleValue::Kind::Storage;
    if (pid->is_list() && pid->items.size() >= 5) {
      const auto& dtype_global = pid->items[1];
      if (dtype_global->kind == PickleValue::Kind::Global) {
        out->storage_dtype = dtype_global->global_name;
      }
      out->storage_key = pid->items[2]->as_string();
      out->storage_location = pid->items[3]->as_string();
      out->storage_numel = pid->items[4]->as_int();
    }
    return out;
  }

  PicklePtr apply_callable(const PicklePtr& callable, const PicklePtr& args) {
    if (callable->kind != PickleValue::Kind::Global) {
      throw std::runtime_error("torch_io: REDUCE 目标不是全局函数");
    }
    const std::string& mod = callable->global_module;
    const std::string& name = callable->global_name;
    if (mod == "torch.jit._pickle" && name == "restore_type_tag") {
      // torch::pickle_save 用 restore_type_tag(value, type_str) 包裹容器：
      // 解包返回原值。
      if (args->is_list() && !args->items.empty()) return args->items[0];
      return std::make_shared<PickleValue>();
    }
    if (mod == "torch.jit._pickle" && name == "build_intlist") {
      return args->is_list() && !args->items.empty() ? args->items[0]
                                                      : std::make_shared<PickleValue>();
    }
    if ((mod == "collections" && name == "OrderedDict") ||
        (mod == "builtins" && name == "dict")) {
      auto d = pick_dict();
      // OrderedDict(items) 常见参数为 list of pairs 或 空
      if (args->is_list() && args->items.size() == 1) {
        auto inner = args->items[0];
        if (inner->kind == PickleValue::Kind::Tuple || inner->kind == PickleValue::Kind::List) {
          for (const auto& p : inner->items) {
            if (p->is_list() && p->items.size() == 2) {
              d->pairs.emplace_back(p->items[0], p->items[1]);
            }
          }
        }
      }
      return d;
    }
    if (mod == "torch._utils" && name == "_rebuild_parameter") {
      // torch.nn.Parameter 序列化为 _rebuild_parameter(data, requires_grad, hooks)
      if (args->is_list() && !args->items.empty()) return args->items[0];
      return std::make_shared<PickleValue>();
    }
    if (mod == "torch._utils" &&
        (name == "_rebuild_tensor_v2" || name == "_rebuild_tensor")) {
      if (!args->is_list() || args->items.size() < 4) {
        throw std::runtime_error("torch_io: _rebuild_tensor 参数不足");
      }
      auto storage = args->items[0];
      int64_t offset = args->items[1]->as_int();
      std::vector<int64_t> sizes;
      for (const auto& x : args->items[2]->items) sizes.push_back(x->as_int());
      std::vector<int64_t> strides;
      for (const auto& x : args->items[3]->items) strides.push_back(x->as_int());

      if (storage->kind != PickleValue::Kind::Storage) {
        throw std::runtime_error("torch_io: tensor 缺少存储引用");
      }
      auto dtype = storage_scalar_type(storage->storage_dtype);
      std::string record = prefix_.empty() ? ("data/" + storage->storage_key)
                                           : (prefix_ + "/data/" + storage->storage_key);
      auto [ptr, size] = reader_.getRecord(record);
      auto raw = torch::from_blob(ptr.get(), {static_cast<int64_t>(size)},
                                  torch::TensorOptions().dtype(torch::kUInt8));
      auto flat_u8 = raw.clone();
      auto flat = flat_u8.view(dtype);  // 1-D

      torch::Tensor out;
      if (sizes.empty()) {
        out = flat.narrow(0, offset, 1).reshape({}).clone();
      } else {
        // 连续化输出，避免依赖原始 strides 的负/非常规布局
        out = flat.as_strided(sizes, strides, offset).contiguous().clone();
      }
      return pick_tensor(out);
    }
    // 其他构造函数：返回占位
    return std::make_shared<PickleValue>();
  }

  std::string hex_byte(uint8_t v) {
    char buf[8];
    std::snprintf(buf, sizeof(buf), "%02x", v);
    return buf;
  }

  uint8_t read_u8() {
    if (pos_ >= data_.size()) throw std::runtime_error("torch_io: pickle 越界");
    return data_[pos_++];
  }
  uint16_t read_u16() {
    if (pos_ + 2 > data_.size()) throw std::runtime_error("torch_io: pickle 越界");
    uint16_t v;
    std::memcpy(&v, data_.data() + pos_, 2);
    pos_ += 2;
    return v;
  }
  uint32_t read_u32() {
    if (pos_ + 4 > data_.size()) throw std::runtime_error("torch_io: pickle 越界");
    uint32_t v;
    std::memcpy(&v, data_.data() + pos_, 4);
    pos_ += 4;
    return v;
  }
  uint64_t read_u64() {
    if (pos_ + 8 > data_.size()) throw std::runtime_error("torch_io: pickle 越界");
    uint64_t v;
    std::memcpy(&v, data_.data() + pos_, 8);
    pos_ += 8;
    return v;
  }
  std::string read_bytes(size_t n) {
    if (pos_ + n > data_.size()) throw std::runtime_error("torch_io: pickle 越界");
    std::string s(reinterpret_cast<const char*>(data_.data() + pos_), n);
    pos_ += n;
    return s;
  }
  std::string read_line() {
    std::string s;
    while (pos_ < data_.size() && data_[pos_] != '\n') {
      s.push_back(static_cast<char>(data_[pos_++]));
    }
    if (pos_ < data_.size()) ++pos_;
    return s;
  }
  int64_t read_long(uint32_t n) {
    uint64_t v = 0;
    uint8_t last = 0;
    for (uint32_t k = 0; k < n && k < 8; ++k) {
      last = read_u8();
      v |= static_cast<uint64_t>(last) << (8 * k);
    }
    // 跳过剩余字节（超 64 位）
    for (uint32_t k = 8; k < n; ++k) read_u8();
    int64_t out = static_cast<int64_t>(v);
    if (n > 0 && n < 8 && (last & 0x80)) {
      out |= ~((static_cast<int64_t>(1) << (8 * n)) - 1);
    }
    return out;
  }

  std::vector<uint8_t> data_;
  size_t pos_ = 0;
  std::vector<Item> stack_;
  std::unordered_map<uint32_t, Item> memo_;
  caffe2::serialize::PyTorchStreamReader& reader_;
  std::string prefix_;
};

std::string find_archive_prefix(caffe2::serialize::PyTorchStreamReader& reader) {
  for (const auto& r : reader.getAllRecords()) {
    if (r.size() >= 8 && r.compare(r.size() - 8, 8, "data.pkl") == 0) {
      size_t slash = r.rfind('/');
      if (slash != std::string::npos) return r.substr(0, slash);
      return "";
    }
  }
  return "";
}

bool is_zip_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  char magic[4] = {0, 0, 0, 0};
  f.read(magic, 4);
  return magic[0] == 'P' && magic[1] == 'K' && magic[2] == 3 && magic[3] == 4;
}

// ---- 写出：PickleValue -> IValue ----
c10::IValue to_ivalue(const PicklePtr& v) {
  switch (v->kind) {
    case PickleValue::Kind::None: return c10::IValue();
    case PickleValue::Kind::Bool: return c10::IValue(v->b);
    case PickleValue::Kind::Int: return c10::IValue(v->i);
    case PickleValue::Kind::Float: return c10::IValue(v->f);
    case PickleValue::Kind::String: return c10::IValue(v->s);
    case PickleValue::Kind::Tensor: return c10::IValue(v->tensor.to(torch::kCPU));
    case PickleValue::Kind::List: {
      auto l = c10::impl::GenericList(c10::AnyType::get());
      for (const auto& it : v->items) l.push_back(to_ivalue(it));
      return c10::IValue(l);
    }
    case PickleValue::Kind::Tuple: {
      std::vector<c10::IValue> elems;
      for (const auto& it : v->items) elems.push_back(to_ivalue(it));
      return c10::IValue(c10::ivalue::Tuple::create(elems));
    }
    case PickleValue::Kind::Dict: {
      auto d = c10::impl::GenericDict(c10::StringType::get(), c10::AnyType::get());
      for (const auto& kv : v->pairs) {
        if (kv.first->kind != PickleValue::Kind::String) {
          throw std::runtime_error("torch_io: dict key 必须是字符串");
        }
        d.insert(kv.first->s, to_ivalue(kv.second));
      }
      return c10::IValue(d);
    }
    default:
      throw std::runtime_error("torch_io: 无法序列化该节点类型");
  }
}

}  // namespace

// -----------------------------------------------------------------------------
//  公共接口
// -----------------------------------------------------------------------------
PicklePtr load_torch_file(const std::string& path) {
  if (!is_zip_file(path)) {
    // 纯 pickle 流（torch::pickle_save 输出）
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("torch_io: 无法打开文件 '" + path + "'");
    std::vector<char> buf((std::istreambuf_iterator<char>(f)),
                          std::istreambuf_iterator<char>());
    auto iv = torch::pickle_load(buf);
    // 通过 pickle_save 往返可复用解析器，但 IValue 直接转换更简单：
    // 这里将 IValue 交给通用解析器不支持，改走 pickle_save 再解析。
    std::vector<uint8_t> bytes(buf.begin(), buf.end());
    // 纯 pickle 流没有 zip 记录，无法承载 Storage 记录；改用 IValue 转换：
    // 简化起见，对所有类型做递归转换。
    std::function<PicklePtr(const c10::IValue&)> conv =
        [&](const c10::IValue& iv) -> PicklePtr {
      auto out = std::make_shared<PickleValue>();
      if (iv.isNone()) out->kind = PickleValue::Kind::None;
      else if (iv.isBool()) { out->kind = PickleValue::Kind::Bool; out->b = iv.toBool(); }
      else if (iv.isInt()) { out->kind = PickleValue::Kind::Int; out->i = iv.toInt(); }
      else if (iv.isDouble()) { out->kind = PickleValue::Kind::Float; out->f = iv.toDouble(); }
      else if (iv.isString()) { out->kind = PickleValue::Kind::String; out->s = iv.toStringRef(); }
      else if (iv.isTensor()) { out->kind = PickleValue::Kind::Tensor; out->tensor = iv.toTensor().to(torch::kCPU).clone(); }
      else if (iv.isList()) {
        out->kind = PickleValue::Kind::List;
        auto l = iv.toList();
        for (size_t k = 0; k < l.size(); ++k) out->items.push_back(conv(l.get(k)));
      } else if (iv.isTuple()) {
        out->kind = PickleValue::Kind::Tuple;
        for (const auto& e : iv.toTuple()->elements()) out->items.push_back(conv(e));
      } else if (iv.isGenericDict()) {
        out->kind = PickleValue::Kind::Dict;
        for (const auto& kv : iv.toGenericDict()) {
          out->pairs.emplace_back(conv(kv.key()), conv(kv.value()));
        }
      } else {
        throw std::runtime_error("torch_io: 不支持的 IValue");
      }
      return out;
    };
    (void)bytes;
    return conv(iv);
  }
  caffe2::serialize::PyTorchStreamReader reader(path);
  std::string prefix = find_archive_prefix(reader);
  std::string record = prefix.empty() ? "data.pkl" : (prefix + "/data.pkl");
  auto [ptr, size] = reader.getRecord(record);
  std::vector<uint8_t> data(static_cast<const uint8_t*>(ptr.get()),
                            static_cast<const uint8_t*>(ptr.get()) + size);
  PickleParser parser(std::move(data), reader, prefix);
  return parser.parse();
}

void save_torch_file(const std::string& path, const PicklePtr& root) {
  auto bytes = torch::pickle_save(to_ivalue(root));
  std::ofstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("torch_io: 无法写入文件 '" + path + "'");
  f.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

}  // namespace quaddec
