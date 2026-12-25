// =============================================================================
//  quaddec_test：评估入口（对应 Python test.py）
//
//  用法：
//    ./quaddec_test --config ../config/default.yaml [--checkpoint xxx.pth]
// =============================================================================
#include "quaddec/training/trainer.h"
#include "quaddec/utils/config.h"
#include "quaddec/utils/logger.h"
#include "quaddec/utils/run_log.h"

#include <iostream>
#include <string>

int main(int argc, char** argv) {
  std::string config_path = "../config/default.yaml";
  std::string checkpoint_override;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--config" && i + 1 < argc) {
      config_path = argv[++i];
    } else if (arg == "--checkpoint" && i + 1 < argc) {
      checkpoint_override = argv[++i];
    } else if (arg == "-h" || arg == "--help") {
      std::cout << "用法: " << argv[0]
                << " --config <path/to/config.yaml> [--checkpoint <ckpt.pth>]\n";
      return 0;
    }
  }
  try {
    auto cfg = quaddec::Config::from_file(config_path);
    quaddec::prepare_config(cfg, config_path);
    if (!checkpoint_override.empty()) cfg.set_string("checkpoint", checkpoint_override);
    // 推理产物写入 run 目录下的 test 子目录
    auto paths = quaddec::prepare_run_dir();
    auto& logger = quaddec::Logger::instance();
    logger.init("quaddec_test", paths.root.string(), "run.log", true);
    return quaddec::run_test(cfg);
  } catch (const std::exception& e) {
    std::cerr << "错误: " << e.what() << std::endl;
    return 1;
  }
}
