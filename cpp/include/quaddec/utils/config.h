// =============================================================================
//  配置管理模块
//
//  解析项目配置使用的 YAML 子集：嵌套映射、内联/块列表、标量、注释。
//  不引入外部依赖（仅标准库），支持层级分组访问：
//      cfg.get_float("lr");
//      cfg.group("core").get_int("stage1_epochs");
// =============================================================================
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace quaddec {

class Config {
 public:
  using Ptr = std::shared_ptr<Config>;

  Config() = default;

  /// 从 YAML 文件加载配置。
  static Config from_file(const std::string& path);

  /// 从 YAML 文本加载配置（便于单元测试与运行时覆盖）。
  static Config from_yaml_string(const std::string& text);

  /// 是否包含指定 key（当前层级）。
  bool contains(const std::string& key) const;

  /// 读取子配置组；不存在时返回空 Config。
  Config group(const std::string& key) const;

  /// 读取子配置组引用；不存在时创建空组。
  Config& group_mut(const std::string& key);

  // ---- 写入接口（解析器与运行时覆盖共用）-----------------------------------
  void set_null(const std::string& key);
  void set_bool(const std::string& key, bool v);
  void set_int(const std::string& key, int64_t v);
  void set_double(const std::string& key, double v);
  void set_string(const std::string& key, std::string v);
  void set_int_list(const std::string& key, std::vector<int64_t> v);
  void set_double_list(const std::string& key, std::vector<double> v);
  void set_string_list(const std::string& key, std::vector<std::string> v);
  /// 按字符串内容自动推断类型后写入。
  void set(const std::string& key, const std::string& value);

  // ---- 读取接口 -------------------------------------------------------------
  std::string get_string(const std::string& key, const std::string& def = "") const;
  int get_int(const std::string& key, int def = 0) const;
  int64_t get_int64(const std::string& key, int64_t def = 0) const;
  float get_float(const std::string& key, float def = 0.0f) const;
  double get_double(const std::string& key, double def = 0.0) const;
  bool get_bool(const std::string& key, bool def = false) const;
  std::vector<int64_t> get_int_list(
      const std::string& key, const std::vector<int64_t>& def = {}) const;
  std::vector<double> get_float_list(
      const std::string& key, const std::vector<double>& def = {}) const;
  std::vector<std::string> get_string_list(
      const std::string& key, const std::vector<std::string>& def = {}) const;

  /// 当前层级的直接子 key（排序去重）。
  std::vector<std::string> keys() const;

  /// 将 model_name 对应的子配置合并提升到顶层（对应 Python train.py 逻辑）。
  void promote_model_section(const std::string& model_name);

  /// 生成多行调试字符串。
  std::string dump(const std::string& prefix = "") const;

 private:
  struct Scalar {
    enum class Kind { Null, Bool, Int, Double, String };
    Kind kind = Kind::Null;
    bool b = false;
    int64_t i = 0;
    double d = 0.0;
    std::string s;
  };
  struct List {
    enum class Kind { Int, Double, String };
    Kind kind = Kind::Int;
    std::vector<int64_t> ints;
    std::vector<double> doubles;
    std::vector<std::string> strings;
  };
  struct Value {
    bool is_list = false;
    Scalar scalar;
    List list;
  };

  std::map<std::string, Value> values_;
  std::map<std::string, Config> groups_;
};

}  // namespace quaddec
