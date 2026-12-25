// =============================================================================
//  运行目录管理实现
// =============================================================================
#include "quaddec/utils/run_log.h"

#include <array>
#include <cstdlib>
#include <ctime>
#include <regex>
#include <stdexcept>

namespace quaddec {

namespace {

std::string env_or_empty(const char* name) {
  const char* v = std::getenv(name);
  return v ? std::string(v) : std::string();
}

std::string sanitize_relative(const std::string& value) {
  std::string out = value;
  out = std::regex_replace(out, std::regex(R"([^A-Za-z0-9._/-]+)"), "_");
  out = std::regex_replace(out, std::regex(R"(/+?)"), "/");
  while (!out.empty() && out.front() == '/') out.erase(out.begin());
  while (!out.empty() && out.back() == '/') out.pop_back();
  return out;
}

// 执行 `git rev-parse --abbrev-ref HEAD` 获取分支名。
std::string get_branch_name() {
  std::string override = env_or_empty("QUADDEC_BRANCH");
  if (!override.empty()) return sanitize_relative(override);

  std::array<char, 256> buf{};
  std::string branch = "unknown";
  FILE* pipe = popen("git rev-parse --abbrev-ref HEAD 2>/dev/null", "r");
  if (pipe) {
    if (fgets(buf.data(), buf.size(), pipe)) {
      std::string line(buf.data());
      while (!line.empty() && (line.back() == '\n' || line.back() == '\r'))
        line.pop_back();
      if (!line.empty() && line != "HEAD") branch = sanitize_relative(line);
    }
    pclose(pipe);
  }
  return branch.empty() ? "unknown" : branch;
}

RunPaths compute_run_paths() {
  std::filesystem::path root;
  std::string override_dir = env_or_empty("QUADDEC_RUN_DIR");
  if (!override_dir.empty()) {
    root = override_dir;
    if (root.is_relative()) root = std::filesystem::current_path() / root;
  } else {
    std::string log_root = env_or_empty("QUADDEC_LOG_ROOT");
    std::filesystem::path base =
        log_root.empty() ? (std::filesystem::current_path() / "log")
                         : std::filesystem::path(log_root);
    root = base / get_branch_name();
    std::string subdir = sanitize_relative(env_or_empty("QUADDEC_RUN_SUBDIR"));
    if (!subdir.empty()) root /= subdir;
    std::string task = sanitize_relative(env_or_empty("QUADDEC_RUN_TASK"));
    if (!task.empty()) root /= task;
  }
  RunPaths p;
  p.root = root.lexically_normal();
  p.run_log = p.root / "run.log";
  p.summary_log = p.root / "summary.log";
  p.engine_dir = p.root / "engine";
  p.output_dir = p.root / "output";
  return p;
}

}  // namespace

void RunPaths::ensure_dirs() const {
  std::error_code ec;
  std::filesystem::create_directories(root, ec);
  std::filesystem::create_directories(engine_dir, ec);
  std::filesystem::create_directories(output_dir, ec);
}

const RunPaths& get_run_paths() {
  static RunPaths paths = compute_run_paths();
  return paths;
}

RunPaths prepare_run_dir() {
  RunPaths paths = get_run_paths();
  paths.ensure_dirs();
  return paths;
}

std::string get_run_id() {
  std::string override = env_or_empty("QUADDEC_RUN_ID");
  if (!override.empty()) {
    std::string cleaned =
        std::regex_replace(override, std::regex(R"([^A-Za-z0-9._-]+)"), "_");
    return cleaned.empty() ? "run" : cleaned;
  }
  std::time_t now = std::time(nullptr);
  std::tm tm_now{};
  localtime_r(&now, &tm_now);
  char buf[32];
  std::strftime(buf, sizeof(buf), "%Y%m%d_%H%M%S", &tm_now);
  return buf;
}

std::string resolve_output_path(const std::string& value) {
  const RunPaths& paths = get_run_paths();
  std::string text = value;
  while (!text.empty() && (text.front() == ' ' || text.front() == '\t'))
    text.erase(text.begin());

  std::string relative;
  bool is_relative = false;
  for (const char* prefix : {"./output/", "output/"}) {
    std::string p(prefix);
    if (text.rfind(p, 0) == 0) {
      relative = text.substr(p.size());
      is_relative = true;
      break;
    }
  }
  if (!is_relative && (text == "./output" || text == "output")) {
    is_relative = true;
    relative = "";
  }
  if (!is_relative) return text;

  auto candidate0 = paths.output_dir / relative;
  std::error_code ec;
  if (std::filesystem::exists(candidate0, ec)) return candidate0.string();
  auto legacy = std::filesystem::current_path() / "output" / relative;
  if (std::filesystem::exists(legacy, ec)) return legacy.string();
  return candidate0.string();
}

}  // namespace quaddec
