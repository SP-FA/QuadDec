// =============================================================================
//  日志模块
//
//  轻量线程安全日志：同时输出到控制台与文件；支持 rank 过滤（仅 rank 0 打印）、
//  计时器（start_timer / stop_timer）用于统计阶段耗时。
//  日志格式与 Python 版本对齐：
//      YYYY-MM-DD HH:MM:SS.mmm | LEVEL | name | message
// =============================================================================
#pragma once

#include <chrono>
#include <cstdio>
#include <fstream>
#include <map>
#include <mutex>
#include <string>

namespace quaddec {

enum class LogLevel { Debug = 0, Info = 1, Warn = 2, Error = 3 };

/// 全局日志器（进程内单例，线程安全）。
class Logger {
 public:
  static Logger& instance();

  void init(const std::string& name, const std::string& log_dir,
            const std::string& log_name, bool console = true,
            const std::string& aggregate_log = "");

  void set_name(const std::string& name) { name_ = name; }
  void set_min_level(LogLevel level) { min_level_ = level; }

  void log(LogLevel level, const std::string& message);

  // ---- 计时器 ---------------------------------------------------------------
  void start_timer(const std::string& key);
  /// 返回耗时秒数；message 非空时同时打印一条 Info 日志。
  double stop_timer(const std::string& key, const std::string& message = "");

  /// 简化接口：按 rank 过滤。
  template <typename... Args>
  void info(int rank, const std::string& msg) {
    if (rank == 0) log(LogLevel::Info, msg);
  }

 private:
  Logger() = default;
  void write_line_locked(const std::string& line);
  static const char* level_str(LogLevel level);

  std::mutex mutex_;
  std::string name_ = "quaddec";
  LogLevel min_level_ = LogLevel::Debug;
  std::ofstream file_;
  std::ofstream aggregate_file_;
  bool console_ = true;
  std::map<std::string, std::chrono::steady_clock::time_point> timers_;
};

#define QD_LOG_INFO(msg) quaddec::Logger::instance().log(quaddec::LogLevel::Info, (msg))
#define QD_LOG_WARN(msg) quaddec::Logger::instance().log(quaddec::LogLevel::Warn, (msg))
#define QD_LOG_ERROR(msg) quaddec::Logger::instance().log(quaddec::LogLevel::Error, (msg))
#define QD_LOG_DEBUG(msg) quaddec::Logger::instance().log(quaddec::LogLevel::Debug, (msg))

}  // namespace quaddec
