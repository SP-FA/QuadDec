// =============================================================================
//  张量通用工具
// =============================================================================
#pragma once

#include <torch/torch.h>
#include <string>

namespace quaddec {

/// 词表分类 logits：对预测特征做 float32 下的 L2 归一化后与词表文本特征
/// 做点积并除以温度。语义与 Python utils.misc.vocab_logits 完全一致。
///
/// Args:
///   z:         [B, C] 模型预测特征
///   vocab_emb: [K, C] CLIP 文本特征（已 L2 归一化）
///   temperature: 温度系数
/// Returns: [B, K] logits（float32）
torch::Tensor vocab_logits(
    const torch::Tensor& z,
    const torch::Tensor& vocab_emb,
    double temperature);

/// 将 CUDA 张量搬到 CPU 并 clone（用于保存 checkpoint / 写入磁盘）。
torch::Tensor to_cpu(const torch::Tensor& t);

}  // namespace quaddec
