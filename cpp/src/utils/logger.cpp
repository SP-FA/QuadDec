// =============================================================================
//  日志模块实现
// =============================================================================
#include "quaddec/utils/logger.h"

#include <ctime>
#include <filesystem>
#include <sstream>

namespace quaddec {

Logger& Logger::instance() {
  static Logger inst;
  return inst;
}

const char* Logger::level_str(LogLevel level) {
  switch (level) {
    case LogLevel::Debug: return "DEBUG";
    case LogLevel::Info: return "INFO";
    case LogLevel::Warn: return "WARN";
    case LogLevel::Error: return "ERROR";
  }
  return "INFO";
}

void Logger::init(const std::string& name, const std::string& log_dir,
                  const std::string& log_name, bool console,
                  const std::string& aggregate_log) {
  std::lock_guard<std::mutex> lock(mutex_);
  name_ = name;
  console_ = console;
  if (!log_dir.empty() && !log_name.empty()) {
    std::error_code ec;
    std::filesystem::create_directories(log_dir, ec);
    file_.open((std::filesystem::path(log_dir) / log_name).string(),
               std::ios::app);
  }
  if (!aggregate_log.empty()) {
    std::error_code ec;
    std::filesystem::create_directories(
        std::filesystem::path(aggregate_log).parent_path(), ec);
    // 聚合日志单独打开（追加写）
    aggregate_file_.open(aggregate_log, std::ios::app);
  }
}

void Logger::write_line_locked(const std::string& line) {
  if (console_) {
    std::fprintf(stdout, "%s\n", line.c_str());
    std::fflush(stdout);
  }
  if (file_.is_open()) {
    file_ << line << "\n";
    file_.flush();
  }
  if (aggregate_file_.is_open()) {
    aggregate_file_ << line << "\n";
    aggregate_file_.flush();
  }
}

void Logger::log(LogLevel level, const std::string& message) {
  if (static_cast<int>(level) < static_cast<int>(min_level_)) return;
  auto now = std::chrono::system_clock::now();
  auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                now.time_since_epoch()) % 1000;
  std::time_t t = std::chrono::system_clock::to_time_t(now);
  std::tm tm_now{};
  localtime_r(&t, &tm_now);
  char ts[64];
  std::snprintf(ts, sizeof(ts), "%04d-%02d-%02d %02d:%02d:%02d.%03d",
                tm_now.tm_year + 1900, tm_now.tm_mon + 1, tm_now.tm_mday,
                tm_now.tm_hour, tm_now.tm_min, tm_now.tm_sec,
                static_cast<int>(ms.count()));

  // 多行消息续行缩进对齐
  std::istringstream is(message);
  std::string line;
  bool first = true;
  std::lock_guard<std::mutex> lock(mutex_);
  while (std::getline(is, line)) {
    if (first) {
      std::ostringstream os;
      os << ts << " | " << level_str(level) << " | " << name_ << " | " << line;
      write_line_locked(os.str());
      first = false;
    } else {
      write_line_locked("    " + line);
    }
  }
}

void Logger::start_timer(const std::string& key) {
  std::lock_guard<std::mutex> lock(mutex_);
  timers_[key] = std::chrono::steady_clock::now();
}

double Logger::stop_timer(const std::string& key, const std::string& message) {
  std::chrono::steady_clock::time_point start;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = timers_.find(key);
    if (it == timers_.end()) return -1.0;
    start = it->second;
    timers_.erase(it);
  }
  double elapsed = std::chrono::duration<double>(
                       std::chrono::steady_clock::now() - start)
                       .count();
  if (!message.empty()) {
    std::ostringstream os;
    os << message << " | 耗时：" << elapsed << "s";
    log(LogLevel::Info, os.str());
  }
  return elapsed;
}

}  // namespace quaddec
