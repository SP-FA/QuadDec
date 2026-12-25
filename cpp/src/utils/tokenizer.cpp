// =============================================================================
//  CLIP BPE 分词器实现
// =============================================================================
#include "quaddec/utils/tokenizer.h"

#include <zlib.h>

#include <algorithm>
#include <cctype>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace quaddec {

namespace {

std::vector<std::string> gz_read_lines(const std::string& path) {
  gzFile gz = gzopen(path.c_str(), "rb");
  if (!gz) throw std::runtime_error("SimpleTokenizer: 无法打开 " + path);
  std::string content;
  char buf[65536];
  int n;
  while ((n = gzread(gz, buf, sizeof(buf))) > 0) content.append(buf, n);
  gzclose(gz);
  std::vector<std::string> lines;
  std::istringstream is(content);
  std::string line;
  while (std::getline(is, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    lines.push_back(line);
  }
  return lines;
}

// 与 Python bytes_to_unicode() 相同的字节 -> 可见字符映射
std::map<uint8_t, std::string> build_byte_encoder() {
  std::vector<uint8_t> bs;
  for (int i = static_cast<int>('!'); i <= static_cast<int>('~'); ++i) bs.push_back(static_cast<uint8_t>(i));
  for (int i = 0xA1; i <= 0xAC; ++i) bs.push_back(static_cast<uint8_t>(i));
  for (int i = 0xAE; i <= 0xFF; ++i) bs.push_back(static_cast<uint8_t>(i));
  std::vector<uint32_t> cs(bs.begin(), bs.end());
  int n = 0;
  for (int b = 0; b < 256; ++b) {
    if (std::find(bs.begin(), bs.end(), static_cast<uint8_t>(b)) == bs.end()) {
      bs.push_back(static_cast<uint8_t>(b));
      cs.push_back(256 + n);
      ++n;
    }
  }
  std::map<uint8_t, std::string> out;
  for (size_t i = 0; i < bs.size(); ++i) {
    // 将码点编码为 UTF-8
    uint32_t cp = cs[i];
    std::string s;
    if (cp < 0x80) s.push_back(static_cast<char>(cp));
    else if (cp < 0x800) {
      s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
      s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
      s.push_back(static_cast<char>(0xE0 | (cp >> 12)));
      s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    out[bs[i]] = s;
  }
  return out;
}

std::string utf8_encode(const std::string& bytes, const std::map<uint8_t, std::string>& enc) {
  std::string out;
  for (unsigned char c : bytes) out += enc.at(c);
  return out;
}

}  // namespace

SimpleTokenizer::SimpleTokenizer(const std::string& bpe_path) {
  byte_encoder_ = build_byte_encoder();
  for (const auto& kv : byte_encoder_) {
    // 解码表用于 ASCII 单字节；多字节字符在 encode 路径中不使用
    if (kv.first < 128) byte_decoder_[kv.second] = kv.first;
  }
  // 重建 bytes_to_unicode 的 Python 插入顺序（按 bs 的构造顺序，而非按键排序）
  std::vector<uint8_t> bs;
  for (int i = static_cast<int>('!'); i <= static_cast<int>('~'); ++i) bs.push_back(static_cast<uint8_t>(i));
  for (int i = 0xA1; i <= 0xAC; ++i) bs.push_back(static_cast<uint8_t>(i));
  for (int i = 0xAE; i <= 0xFF; ++i) bs.push_back(static_cast<uint8_t>(i));
  for (int b = 0; b < 256; ++b) {
    if (std::find(bs.begin(), bs.end(), static_cast<uint8_t>(b)) == bs.end()) {
      bs.push_back(static_cast<uint8_t>(b));
    }
  }
  auto lines = gz_read_lines(bpe_path);
  // 与 Python 一致：merges = lines[1:49152-256-2+1]
  size_t end_merge = std::min<size_t>(lines.size(), 49152 - 256 - 2 + 1);
  std::vector<std::pair<std::string, std::string>> merges;
  std::vector<std::string> vocab;
  // Python 顺序：先按 bs 插入顺序的 bytes 字符，再追加其 '</w>' 版本
  std::vector<std::string> byte_chars;
  byte_chars.reserve(bs.size());
  for (uint8_t b : bs) byte_chars.push_back(byte_encoder_.at(b));
  for (const auto& c : byte_chars) vocab.push_back(c);
  for (const auto& c : byte_chars) vocab.push_back(c + "</w>");
  for (size_t i = 1; i < end_merge; ++i) {
    std::istringstream ls(lines[i]);
    std::string a, b;
    if (!(ls >> a >> b)) continue;
    merges.emplace_back(a, b);
    vocab.push_back(a + b);
  }
  vocab.push_back("<|startoftext|>");
  vocab.push_back("<|endoftext|>");
  for (size_t i = 0; i < vocab.size(); ++i) encoder_[vocab[i]] = static_cast<int64_t>(i);
  for (size_t i = 0; i < merges.size(); ++i) bpe_ranks_[merges[i]] = static_cast<int64_t>(i);
}

int64_t SimpleTokenizer::token_to_id(const std::string& token) const {
  auto it = encoder_.find(token);
  if (it == encoder_.end()) throw std::runtime_error("SimpleTokenizer: 未知 token '" + token + "'");
  return it->second;
}

std::string SimpleTokenizer::basic_clean(const std::string& text) {
  // 去除首尾空白（近似 ftfy.fix_text + html.unescape）
  size_t b = 0, e = text.size();
  while (b < e && std::isspace(static_cast<unsigned char>(text[b]))) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(text[e - 1]))) --e;
  return text.substr(b, e - b);
}

std::string SimpleTokenizer::whitespace_clean(const std::string& text) {
  std::string out;
  bool prev_ws = false;
  for (char c : text) {
    if (std::isspace(static_cast<unsigned char>(c))) {
      if (!prev_ws) out.push_back(' ');
      prev_ws = true;
    } else {
      out.push_back(c);
      prev_ws = false;
    }
  }
  while (!out.empty() && out.back() == ' ') out.pop_back();
  return out;
}

std::vector<std::string> SimpleTokenizer::pre_tokenize(const std::string& text) const {
  // ASCII 近似正则：'s|'t|'re|'ve|'m|'ll|'d | 连续字母 | 单个数字 | 连续非空白非字母数字
  std::vector<std::string> tokens;
  size_t i = 0;
  const size_t n = text.size();
  auto is_letter = [](unsigned char c) { return std::isalpha(c); };
  auto is_digit = [](unsigned char c) { return std::isdigit(c); };
  while (i < n) {
    unsigned char c = static_cast<unsigned char>(text[i]);
    if (std::isspace(c)) { ++i; continue; }
    if (c == '\'') {
      std::string rest = text.substr(i + 1, 2);
      std::string low = rest;
      for (auto& ch : low) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
      if (low.rfind("s", 0) == 0 || low.rfind("t", 0) == 0 || low.rfind("m", 0) == 0 || low.rfind("d", 0) == 0) {
        tokens.push_back(text.substr(i, 2));
        i += 2;
        continue;
      }
      if (low.size() >= 2 && (low.rfind("re", 0) == 0 || low.rfind("ve", 0) == 0 || low.rfind("ll", 0) == 0)) {
        tokens.push_back(text.substr(i, 3));
        i += 3;
        continue;
      }
      // 其他撇号归入非字母数字序列
    }
    if (is_letter(c)) {
      size_t j = i;
      while (j < n && is_letter(static_cast<unsigned char>(text[j]))) ++j;
      tokens.push_back(text.substr(i, j - i));
      i = j;
    } else if (is_digit(c)) {
      tokens.push_back(text.substr(i, 1));
      ++i;
    } else {
      size_t j = i;
      while (j < n) {
        unsigned char cj = static_cast<unsigned char>(text[j]);
        if (std::isspace(cj) || is_letter(cj) || is_digit(cj)) break;
        ++j;
      }
      tokens.push_back(text.substr(i, j - i));
      i = j;
    }
  }
  return tokens;
}

std::string SimpleTokenizer::bpe(const std::string& token) const {
  auto it = cache_.find(token);
  if (it != cache_.end()) return it->second;
  // 字节映射后按字符切分，最后一个 char 附加 </w>
  std::string mapped = utf8_encode(token, byte_encoder_);
  // 按 UTF-8 码点切分为符号序列
  std::vector<std::string> word;
  for (size_t i = 0; i < mapped.size();) {
    unsigned char c = static_cast<unsigned char>(mapped[i]);
    size_t len = 1;
    if (c >= 0xF0) len = 4;
    else if (c >= 0xE0) len = 3;
    else if (c >= 0xC0) len = 2;
    word.push_back(mapped.substr(i, len));
    i += len;
  }
  if (word.empty()) return token + "</w>";
  word.back() += "</w>";

  if (word.size() == 1) {
    cache_[token] = word[0];
    return word[0];
  }
  auto get_pairs = [](const std::vector<std::string>& w) {
    std::set<std::pair<std::string, std::string>> pairs;
    for (size_t i = 0; i + 1 < w.size(); ++i) pairs.emplace(w[i], w[i + 1]);
    return pairs;
  };
  while (true) {
    auto pairs = get_pairs(word);
    if (pairs.empty()) break;
    std::pair<std::string, std::string> bigram;
    int64_t best_rank = std::numeric_limits<int64_t>::max();
    bool found = false;
    for (const auto& p : pairs) {
      auto rit = bpe_ranks_.find(p);
      if (rit != bpe_ranks_.end() && rit->second < best_rank) {
        best_rank = rit->second;
        bigram = p;
        found = true;
      }
    }
    if (!found) break;
    const auto& first = bigram.first;
    const auto& second = bigram.second;
    std::vector<std::string> new_word;
    size_t i = 0;
    while (i < word.size()) {
      auto it2 = std::find(word.begin() + i, word.end(), first);
      if (it2 == word.end()) {
        new_word.insert(new_word.end(), word.begin() + i, word.end());
        break;
      }
      size_t j = static_cast<size_t>(it2 - word.begin());
      new_word.insert(new_word.end(), word.begin() + i, word.begin() + j);
      i = j;
      if (word[i] == first && i + 1 < word.size() && word[i + 1] == second) {
        new_word.push_back(first + second);
        i += 2;
      } else {
        new_word.push_back(word[i]);
        i += 1;
      }
    }
    word = std::move(new_word);
    if (word.size() == 1) break;
  }
  std::string out;
  for (size_t i = 0; i < word.size(); ++i) {
    if (i) out += " ";
    out += word[i];
  }
  cache_[token] = out;
  return out;
}

std::vector<std::string> SimpleTokenizer::tokenize(const std::string& text) const {
  std::string cleaned = whitespace_clean(basic_clean(text));
  std::transform(cleaned.begin(), cleaned.end(), cleaned.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  std::vector<std::string> out;
  for (const auto& tok : pre_tokenize(cleaned)) {
    std::string b = bpe(tok);
    std::istringstream is(b);
    std::string piece;
    while (is >> piece) out.push_back(piece);
  }
  return out;
}

std::vector<int64_t> SimpleTokenizer::encode(const std::string& text) const {
  std::vector<int64_t> ids;
  for (const auto& tok : tokenize(text)) {
    auto it = encoder_.find(tok);
    if (it == encoder_.end()) {
      throw std::runtime_error("SimpleTokenizer: 未知 BPE token '" + tok + "'");
    }
    ids.push_back(it->second);
  }
  return ids;
}

torch::Tensor SimpleTokenizer::encode_batch(const std::vector<std::string>& texts,
                                            int64_t context_length) const {
  const int64_t sot = token_to_id("<|startoftext|>");
  const int64_t eot = token_to_id("<|endoftext|>");
  std::vector<int64_t> data(texts.size() * context_length, 0);
  for (size_t row = 0; row < texts.size(); ++row) {
    std::vector<int64_t> ids;
    ids.push_back(sot);
    auto enc = encode(texts[row]);
    for (auto id : enc) ids.push_back(id);
    ids.push_back(eot);
    if (static_cast<int64_t>(ids.size()) > context_length) {
      std::vector<int64_t> truncated;
      truncated.push_back(sot);
      for (int64_t i = 1; i < context_length - 1 && i < static_cast<int64_t>(ids.size()) - 1; ++i) {
        truncated.push_back(ids[i]);
      }
      truncated.push_back(eot);
      ids = truncated;
    }
    for (size_t k = 0; k < ids.size() && k < static_cast<size_t>(context_length); ++k) {
      data[row * context_length + k] = ids[k];
    }
  }
  return torch::tensor(data, torch::dtype(torch::kLong))
      .view({static_cast<int64_t>(texts.size()), context_length});
}

}  // namespace quaddec
