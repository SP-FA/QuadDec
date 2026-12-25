// =============================================================================
//  训练主流程（对应 Python train.py）
//
//  职责：
//    * 多卡启动：单进程内启动 world_size 个训练线程，每线程一张 GPU
//    * Stage 1（Object Evidence Warmup，仅 CORE 且 stage1_epochs>0）
//    * Stage 2（完整 CZSL 训练）
//    * 词表文本嵌入构建与同步
//    * 评估、最佳模型保存、checkpoint 续训
// =============================================================================
#pragma once

#include "quaddec/models/model.h"
#include "quaddec/utils/config.h"

namespace quaddec {

/// 解析配置：填充 dim、提升 model_name 子配置到顶层、解析关键路径。
void prepare_config(Config& cfg, const std::string& config_path);

/// 训练入口（world_size=1 时同步执行；>1 时 spawn 线程）。
int run_train(const Config& cfg);

/// 评估入口（对应 Python test.py）。
int run_test(const Config& cfg);

}  // namespace quaddec
