// =============================================================================
//  CLIP BPE 分词器（对应 Python clip_modules/tokenization_clip.py）
//
//  支持 ASCII 文本（本项目数据集与 prompt 模板均为 ASCII 英文），实现与
//  Python SimpleTokenizer 相同的 BPE 合并与 context_length 编码语义。
//  BPE 词表来自 clip_modules/bpe_simple_vocab_16e6.txt.gz（gzip 压缩）。
// =============================================================================
#pragma once

#include <torch/torch.h>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace quaddec {

class SimpleTokenizer {
 public:
  /// bpe_path 为 bpe_simple_vocab_16e6.txt.gz 路径。
  explicit SimpleTokenizer(const std::string& bpe_path);

  /// 批量编码文本列表：返回 [N, context_length] long。
  /// 语义：每行 = [sot] + encode(text)[:ctx-2] + [eot] + 0 填充。
  torch::Tensor encode_batch(const std::vector<std::string>& texts,
                             int64_t context_length = 8) const;

  int64_t token_to_id(const std::string& token) const;
  std::vector<int64_t> encode(const std::string& text) const;
  std::vector<std::string> tokenize(const std::string& text) const;

 private:
  std::string bpe(const std::string& token) const;
  std::vector<std::string> pre_tokenize(const std::string& text) const;
  static std::string basic_clean(const std::string& text);
  static std::string whitespace_clean(const std::string& text);

  std::map<std::string, int64_t> encoder_;
  std::map<std::pair<std::string, std::string>, int64_t> bpe_ranks_;
  std::map<uint8_t, std::string> byte_encoder_;
  std::map<std::string, uint8_t> byte_decoder_;
  mutable std::map<std::string, std::string> cache_;
};

}  // namespace quaddec
