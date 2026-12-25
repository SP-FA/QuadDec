// =============================================================================
//  配置管理模块实现：YAML 子集解析器
// =============================================================================
#include "quaddec/utils/config.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <fstream>
#include <sstream>

namespace quaddec {

namespace {

std::string trim(const std::string& s) {
  size_t b = 0;
  while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
  size_t e = s.size();
  while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
  return s.substr(b, e - b);
}

// 去除行内注释（忽略引号内的 #）。
std::string strip_comment(const std::string& line) {
  bool in_single = false, in_double = false;
  for (size_t i = 0; i < line.size(); ++i) {
    char c = line[i];
    if (c == '\'' && !in_double) in_single = !in_single;
    else if (c == '"' && !in_single) in_double = !in_double;
    else if (c == '#' && !in_single && !in_double) return line.substr(0, i);
  }
  return line;
}

std::string unquote(const std::string& s) {
  if (s.size() >= 2 &&
      ((s.front() == '"' && s.back() == '"') ||
       (s.front() == '\'' && s.back() == '\''))) {
    return s.substr(1, s.size() - 2);
  }
  return s;
}

bool is_quoted(const std::string& s) {
  return s.size() >= 2 &&
         ((s.front() == '"' && s.back() == '"') ||
          (s.front() == '\'' && s.back() == '\''));
}

bool is_null_literal(const std::string& s) {
  return s.empty() || s == "null" || s == "~" || s == "Null" || s == "NULL";
}

bool parse_int64(const std::string& s, int64_t& out) {
  if (s.empty()) return false;
  char* end = nullptr;
  errno = 0;
  long long v = std::strtoll(s.c_str(), &end, 10);
  if (errno != 0 || end == s.c_str() || *end != '\0') return false;
  out = static_cast<int64_t>(v);
  return true;
}

bool parse_double(const std::string& s, double& out) {
  if (s.empty()) return false;
  char* end = nullptr;
  errno = 0;
  double v = std::strtod(s.c_str(), &end);
  if (errno != 0 || end == s.c_str() || *end != '\0') return false;
  out = v;
  return true;
}

// 拆分内联列表 `[a, b, c]` 的内容（忽略引号内逗号）。
std::vector<std::string> split_inline_list(const std::string& text) {
  std::vector<std::string> out;
  std::string cur;
  bool in_single = false, in_double = false;
  for (char c : text) {
    if (c == '\'' && !in_double) in_single = !in_single;
    else if (c == '"' && !in_single) in_double = !in_double;
    if (c == ',' && !in_single && !in_double) {
      out.push_back(trim(cur));
      cur.clear();
    } else {
      cur.push_back(c);
    }
  }
  if (!trim(cur).empty()) out.push_back(trim(cur));
  return out;
}

// 解析内联标量/列表并写入 Config。
void assign_inline(Config& cfg, const std::string& key, const std::string& raw) {
  std::string s = trim(raw);
  if (is_null_literal(s)) {
    cfg.set_null(key);
    return;
  }
  if (s.size() >= 2 && s.front() == '[' && s.back() == ']') {
    auto parts = split_inline_list(s.substr(1, s.size() - 2));
    // 空列表：默认按 int 列表写入（调用方可通过 get_*_list 取空）
    if (parts.empty()) {
      cfg.set_int_list(key, {});
      return;
    }
    std::vector<int64_t> ints;
    bool all_int = true;
    for (auto& p : parts) {
      int64_t v;
      if (parse_int64(trim(p), v)) ints.push_back(v);
      else { all_int = false; break; }
    }
    if (all_int) {
      cfg.set_int_list(key, ints);
      return;
    }
    std::vector<double> dbls;
    bool all_dbl = true;
    for (auto& p : parts) {
      double v;
      if (parse_double(trim(p), v)) dbls.push_back(v);
      else { all_dbl = false; break; }
    }
    if (all_dbl) {
      cfg.set_double_list(key, dbls);
      return;
    }
    std::vector<std::string> strs;
    for (auto& p : parts) strs.push_back(unquote(trim(p)));
    cfg.set_string_list(key, strs);
    return;
  }
  if (is_quoted(s)) {
    cfg.set_string(key, unquote(s));
    return;
  }
  if (s == "true" || s == "True" || s == "TRUE") { cfg.set_bool(key, true); return; }
  if (s == "false" || s == "False" || s == "FALSE") { cfg.set_bool(key, false); return; }
  int64_t iv;
  if (parse_int64(s, iv)) { cfg.set_int(key, iv); return; }
  double dv;
  if (parse_double(s, dv)) { cfg.set_double(key, dv); return; }
  cfg.set_string(key, s);
}

struct Line {
  int indent;
  std::string text;
};

std::vector<Line> preprocess(const std::string& text) {
  std::vector<Line> lines;
  std::istringstream is(text);
  std::string raw;
  while (std::getline(is, raw)) {
    std::string no_comment = strip_comment(raw);
    std::string trimmed = trim(no_comment);
    if (trimmed.empty()) continue;
    int indent = 0;
    for (char c : no_comment) {
      if (c == ' ') ++indent;
      else if (c == '\t') indent += 4;
      else break;
    }
    lines.push_back({indent, trimmed});
  }
  return lines;
}

// 解析缩进映射块。
void parse_mapping(const std::vector<Line>& lines, size_t& idx, size_t end,
                   int base_indent, Config& cfg) {
  while (idx < end) {
    const Line& ln = lines[idx];
    if (ln.indent < base_indent) break;
    if (ln.indent > base_indent) { ++idx; continue; }
    const std::string& text = ln.text;
    // 寻找未被引号包裹的 ':'
    size_t colon = std::string::npos;
    bool in_single = false, in_double = false;
    for (size_t i = 0; i < text.size(); ++i) {
      char c = text[i];
      if (c == '\'' && !in_double) in_single = !in_single;
      else if (c == '"' && !in_single) in_double = !in_double;
      else if (c == ':' && !in_single && !in_double) { colon = i; break; }
    }
    if (colon == std::string::npos) { ++idx; continue; }
    std::string key = unquote(trim(text.substr(0, colon)));
    std::string rest = trim(text.substr(colon + 1));
    ++idx;
    if (!rest.empty()) {
      assign_inline(cfg, key, rest);
      continue;
    }
    // 值为空：检查下一行是否构成子块（映射或块列表）
    if (idx < end && lines[idx].indent > base_indent) {
      int child_indent = lines[idx].indent;
      if (!lines[idx].text.empty() && lines[idx].text[0] == '-') {
        // 块列表：收集所有项
        std::vector<std::string> items;
        while (idx < end && lines[idx].indent == child_indent &&
               !lines[idx].text.empty() && lines[idx].text[0] == '-') {
          items.push_back(trim(lines[idx].text.substr(1)));
          ++idx;
        }
        // 优先解析为整型/浮点列表，否则字符串列表
        std::vector<int64_t> ints;
        bool all_int = true;
        for (auto& it : items) {
          int64_t v;
          if (parse_int64(it, v)) ints.push_back(v);
          else { all_int = false; break; }
        }
        if (all_int) {
          cfg.set_int_list(key, ints);
        } else {
          std::vector<double> dbls;
          bool all_dbl = true;
          for (auto& it : items) {
            double v;
            if (parse_double(it, v)) dbls.push_back(v);
            else { all_dbl = false; break; }
          }
          if (all_dbl) {
            cfg.set_double_list(key, dbls);
          } else {
            std::vector<std::string> strs;
            for (auto& it : items) strs.push_back(unquote(it));
            cfg.set_string_list(key, strs);
          }
        }
      } else {
        Config& sub = cfg.group_mut(key);
        parse_mapping(lines, idx, end, child_indent, sub);
      }
    } else {
      cfg.set_null(key);
    }
  }
}

}  // namespace

// -----------------------------------------------------------------------------
//  写入接口
// -----------------------------------------------------------------------------
void Config::set_null(const std::string& key) {
  values_[key] = Value{};
}
void Config::set_bool(const std::string& key, bool v) {
  Value val;
  val.scalar.kind = Scalar::Kind::Bool;
  val.scalar.b = v;
  values_[key] = val;
}
void Config::set_int(const std::string& key, int64_t v) {
  Value val;
  val.scalar.kind = Scalar::Kind::Int;
  val.scalar.i = v;
  values_[key] = val;
}
void Config::set_double(const std::string& key, double v) {
  Value val;
  val.scalar.kind = Scalar::Kind::Double;
  val.scalar.d = v;
  values_[key] = val;
}
void Config::set_string(const std::string& key, std::string v) {
  Value val;
  val.scalar.kind = Scalar::Kind::String;
  val.scalar.s = std::move(v);
  values_[key] = val;
}
void Config::set_int_list(const std::string& key, std::vector<int64_t> v) {
  Value val;
  val.is_list = true;
  val.list.kind = List::Kind::Int;
  val.list.ints = std::move(v);
  values_[key] = val;
}
void Config::set_double_list(const std::string& key, std::vector<double> v) {
  Value val;
  val.is_list = true;
  val.list.kind = List::Kind::Double;
  val.list.doubles = std::move(v);
  values_[key] = val;
}
void Config::set_string_list(const std::string& key, std::vector<std::string> v) {
  Value val;
  val.is_list = true;
  val.list.kind = List::Kind::String;
  val.list.strings = std::move(v);
  values_[key] = val;
}

void Config::set(const std::string& key, const std::string& value) {
  assign_inline(*this, key, value);
}

// -----------------------------------------------------------------------------
//  读取接口
// -----------------------------------------------------------------------------
bool Config::contains(const std::string& key) const {
  return values_.count(key) > 0 || groups_.count(key) > 0;
}
Config Config::group(const std::string& key) const {
  auto it = groups_.find(key);
  return it == groups_.end() ? Config() : it->second;
}
Config& Config::group_mut(const std::string& key) {
  return groups_[key];
}

#define QD_SCALAR_GETTER(NAME, KIND, TYPE, FIELD)                               \
  std::optional<TYPE> NAME##_impl(const Value& v, const std::string& key) {     \
    if (v.is_list) throw std::runtime_error("Config: '" + key + "' 应为标量");  \
    if (v.scalar.kind == Scalar::Kind::KIND) return v.scalar.FIELD;             \
    return std::nullopt;                                                        \
  }

std::string Config::get_string(const std::string& key, const std::string& def) const {
  auto it = values_.find(key);
  if (it == values_.end()) return def;
  const Value& v = it->second;
  if (v.is_list) return def;
  switch (v.scalar.kind) {
    case Scalar::Kind::String: return v.scalar.s;
    case Scalar::Kind::Int: return std::to_string(v.scalar.i);
    case Scalar::Kind::Double: {
      std::ostringstream os;
      os << v.scalar.d;
      return os.str();
    }
    case Scalar::Kind::Bool: return v.scalar.b ? "true" : "false";
    default: return def;
  }
}
int64_t Config::get_int64(const std::string& key, int64_t def) const {
  auto it = values_.find(key);
  if (it == values_.end() || it->second.is_list) return def;
  const Scalar& s = it->second.scalar;
  if (s.kind == Scalar::Kind::Int) return s.i;
  if (s.kind == Scalar::Kind::Double) return static_cast<int64_t>(s.d);
  if (s.kind == Scalar::Kind::Bool) return s.b ? 1 : 0;
  return def;
}
int Config::get_int(const std::string& key, int def) const {
  return static_cast<int>(get_int64(key, def));
}
double Config::get_double(const std::string& key, double def) const {
  auto it = values_.find(key);
  if (it == values_.end() || it->second.is_list) return def;
  const Scalar& s = it->second.scalar;
  if (s.kind == Scalar::Kind::Double) return s.d;
  if (s.kind == Scalar::Kind::Int) return static_cast<double>(s.i);
  if (s.kind == Scalar::Kind::Bool) return s.b ? 1.0 : 0.0;
  return def;
}
float Config::get_float(const std::string& key, float def) const {
  return static_cast<float>(get_double(key, static_cast<double>(def)));
}
bool Config::get_bool(const std::string& key, bool def) const {
  auto it = values_.find(key);
  if (it == values_.end() || it->second.is_list) return def;
  const Scalar& s = it->second.scalar;
  if (s.kind == Scalar::Kind::Bool) return s.b;
  if (s.kind == Scalar::Kind::Int) return s.i != 0;
  if (s.kind == Scalar::Kind::Double) return s.d != 0.0;
  return def;
}

std::vector<int64_t> Config::get_int_list(
    const std::string& key, const std::vector<int64_t>& def) const {
  auto it = values_.find(key);
  if (it == values_.end()) return def;
  const Value& v = it->second;
  if (!v.is_list) return def;
  if (v.list.kind == List::Kind::Int) return v.list.ints;
  if (v.list.kind == List::Kind::Double) {
    std::vector<int64_t> out;
    out.reserve(v.list.doubles.size());
    for (double x : v.list.doubles) out.push_back(static_cast<int64_t>(x));
    return out;
  }
  return def;
}
std::vector<double> Config::get_float_list(
    const std::string& key, const std::vector<double>& def) const {
  auto it = values_.find(key);
  if (it == values_.end()) return def;
  const Value& v = it->second;
  if (!v.is_list) return def;
  if (v.list.kind == List::Kind::Double) return v.list.doubles;
  if (v.list.kind == List::Kind::Int) {
    std::vector<double> out;
    out.reserve(v.list.ints.size());
    for (int64_t x : v.list.ints) out.push_back(static_cast<double>(x));
    return out;
  }
  return def;
}
std::vector<std::string> Config::get_string_list(
    const std::string& key, const std::vector<std::string>& def) const {
  auto it = values_.find(key);
  if (it == values_.end()) return def;
  const Value& v = it->second;
  if (!v.is_list) return def;
  if (v.list.kind == List::Kind::String) return v.list.strings;
  return def;
}

std::vector<std::string> Config::keys() const {
  std::vector<std::string> out;
  for (auto& kv : values_) out.push_back(kv.first);
  for (auto& kv : groups_) out.push_back(kv.first);
  std::sort(out.begin(), out.end());
  out.erase(std::unique(out.begin(), out.end()), out.end());
  return out;
}

void Config::promote_model_section(const std::string& model_name) {
  if (model_name.empty() || groups_.count(model_name) == 0) return;
  const Config& section = groups_.at(model_name);
  for (auto& kv : section.values_) values_[kv.first] = kv.second;
  for (auto& kv : section.groups_) groups_[kv.first] = kv.second;
}

std::string Config::dump(const std::string& prefix) const {
  std::ostringstream os;
  for (auto& kv : values_) {
    const Value& v = kv.second;
    os << prefix << kv.first << " = ";
    if (v.is_list) {
      os << "[";
      if (v.list.kind == List::Kind::Int) {
        for (size_t i = 0; i < v.list.ints.size(); ++i)
          os << (i ? ", " : "") << v.list.ints[i];
      } else if (v.list.kind == List::Kind::Double) {
        for (size_t i = 0; i < v.list.doubles.size(); ++i)
          os << (i ? ", " : "") << v.list.doubles[i];
      } else {
        for (size_t i = 0; i < v.list.strings.size(); ++i)
          os << (i ? ", " : "") << v.list.strings[i];
      }
      os << "]";
    } else {
      switch (v.scalar.kind) {
        case Scalar::Kind::Bool: os << (v.scalar.b ? "true" : "false"); break;
        case Scalar::Kind::Int: os << v.scalar.i; break;
        case Scalar::Kind::Double: os << v.scalar.d; break;
        case Scalar::Kind::String: os << v.scalar.s; break;
        default: os << "null"; break;
      }
    }
    os << "\n";
  }
  for (auto& kv : groups_) os << kv.second.dump(prefix + kv.first + ".");
  return os.str();
}

Config Config::from_yaml_string(const std::string& text) {
  Config cfg;
  auto lines = preprocess(text);
  size_t idx = 0;
  int base_indent = lines.empty() ? 0 : lines[0].indent;
  parse_mapping(lines, idx, lines.size(), base_indent, cfg);
  return cfg;
}

Config Config::from_file(const std::string& path) {
  std::ifstream ifs(path);
  if (!ifs) throw std::runtime_error("Config: 无法打开配置文件 '" + path + "'");
  std::ostringstream os;
  os << ifs.rdbuf();
  return from_yaml_string(os.str());
}

}  // namespace quaddec
