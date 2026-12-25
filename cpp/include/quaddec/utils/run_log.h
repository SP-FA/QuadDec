// =============================================================================
//  运行目录管理（对应 Python utils/runlog.py）
//
//  统一管理一次训练/推理产生的所有文件，产物落在同一 run 目录：
//      <run_root>/
//        run.log            聚合运行日志
//        engine/train.log   训练细节
//        engine/eval.log    评估细节
//        output/            模型 checkpoint / 可视化 / loss 曲线
//
//  目录解析优先级：
//    1. QUADDEC_RUN_DIR 环境变量（完整覆盖）
//    2. QUADDEC_LOG_ROOT（默认 <cwd>/log）/<git 分支>/<subdir>/<task>
// =============================================================================
#pragma once

#include <filesystem>
#include <string>

namespace quaddec {

struct RunPaths {
  std::filesystem::path root;
  std::filesystem::path run_log;
  std::filesystem::path summary_log;
  std::filesystem::path engine_dir;
  std::filesystem::path output_dir;

  void ensure_dirs() const;
};

/// 解析本次运行的目录（进程内缓存）。
const RunPaths& get_run_paths();

/// 创建目录树并返回路径。
RunPaths prepare_run_dir();

/// 生成/读取本次运行唯一 id。
std::string get_run_id();

/// 解析配置中形如 "./output/..." 的相对路径到当前 run。
std::string resolve_output_path(const std::string& value);

}  // namespace quaddec
