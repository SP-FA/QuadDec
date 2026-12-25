// =============================================================================
//  quaddec_train：训练入口（对应 Python train.py）
//
//  用法：
//    ./quaddec_train --config ../config/default.yaml
// =============================================================================
#include "quaddec/training/trainer.h"
#include "quaddec/utils/config.h"
#include "quaddec/utils/logger.h"
#include "quaddec/utils/run_log.h"

#include <iostream>
#include <string>

int main(int argc, char** argv) {
  std::string config_path = "../config/default.yaml";
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--config" && i + 1 < argc) {
      config_path = argv[++i];
    } else if (arg == "-h" || arg == "--help") {
      std::cout << "用法: " << argv[0] << " --config <path/to/config.yaml>\n";
      return 0;
    }
  }
  try {
    auto cfg = quaddec::Config::from_file(config_path);
    quaddec::prepare_config(cfg, config_path);
    auto paths = quaddec::prepare_run_dir();
    auto& logger = quaddec::Logger::instance();
    logger.init("quaddec_train", paths.root.string(), "run.log", true);
    const std::string run_id = quaddec::get_run_id();
    {
      std::ostringstream os;
      os << "Run directory: " << paths.root.string() << "\n"
         << "  run id:   " << run_id << "\n"
         << "  run log:  " << paths.run_log.string() << "\n"
         << "  output:   " << paths.output_dir.string();
      logger.log(quaddec::LogLevel::Info, os.str());
    }
    return quaddec::run_train(cfg);
  } catch (const std::exception& e) {
    std::cerr << "错误: " << e.what() << std::endl;
    return 1;
  }
}
