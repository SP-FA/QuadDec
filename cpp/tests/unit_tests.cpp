// =============================================================================
//  轻量单元测试：配置解析 / 词表 / 记忆库数学 / 张量工具等
// =============================================================================
#include "quaddec/criterions/criterions.h"
#include "quaddec/data/dataset.h"
#include "quaddec/ops/cuda_kernels.h"
#include "quaddec/ops/memory_bank.h"
#include "quaddec/utils/config.h"
#include "quaddec/utils/tensor_utils.h"
#include "quaddec/utils/tokenizer.h"
#include "quaddec/utils/torch_io.h"

#include <cmath>
#include <filesystem>
#include <iostream>
#include <string>

using namespace quaddec;

namespace {

int g_failed = 0;

void expect(bool cond, const std::string& msg) {
  if (cond) {
    std::cout << "[PASS] " << msg << std::endl;
  } else {
    std::cout << "[FAIL] " << msg << std::endl;
    ++g_failed;
  }
}

void expect_near(double a, double b, double tol, const std::string& msg) {
  bool ok = std::fabs(a - b) <= tol;
  if (!ok) std::cout << "  got " << a << " vs " << b << std::endl;
  expect(ok, msg);
}

void test_config() {
  std::string yaml = R"(
# comment
dataset_name: "C_GQA"
B: 16
use_amp: false
lr: 0.00005
layer_indices: [16, 17, 18, 19, 20, 21, 22, 23]
gpus: "0,1"
core:
  stage1_epochs: 1
  memory_bank_gate_scale: 0.1
  memory_bank_gate_scale_sweep: [0.05, 0.1, 0.2]
)";
  auto cfg = Config::from_yaml_string(yaml);
  expect(cfg.get_string("dataset_name") == "C_GQA", "config: 字符串值");
  expect(cfg.get_int("B") == 16, "config: 整数");
  expect(cfg.get_bool("use_amp") == false, "config: 布尔");
  expect_near(cfg.get_double("lr"), 0.00005, 1e-12, "config: 浮点");
  auto li = cfg.get_int_list("layer_indices");
  expect(li.size() == 8 && li[0] == 16 && li[7] == 23, "config: 内联整型列表");
  auto core = cfg.group("core");
  expect(core.get_int("stage1_epochs") == 1, "config: 嵌套组");
  auto sweep = core.get_float_list("memory_bank_gate_scale_sweep");
  expect(sweep.size() == 3 && std::fabs(sweep[0] - 0.05) < 1e-9, "config: 浮点列表");
  cfg.promote_model_section("core");
  expect(cfg.get_int("stage1_epochs") == 1, "config: promote_model_section");
}

void test_tensor_utils() {
  auto z = torch::tensor({{1.0f, 2.0f}}, torch::dtype(torch::kFloat32));
  auto emb = torch::tensor({{3.0f, 4.0f}, {1.0f, 0.0f}}, torch::dtype(torch::kFloat32));
  auto logits = vocab_logits(z, emb, 0.1);
  // z 归一化后 (0.4472, 0.8944); emb 未归一化 (3,4) 与 (1,0)
  // logits = dot / 0.1
  expect_near(logits[0][0].item<double>(), (0.4472 * 3 + 0.8944 * 4) / 0.1, 2e-2,
              "vocab_logits 数值");
  expect_near(logits[0][1].item<double>(), 0.4472 / 0.1, 2e-2, "vocab_logits 第二列");
}

void test_memory_bank_math() {
  // 构造两个类的合成数据，检查类得分：同类应高于异类
  torch::manual_seed(0);
  const int64_t D = 8, n_attrs = 2, n_objs = 2, n_layers = 1, n_per = 4;
  PatchMemoryBank::Options opts;
  opts.dim = D;
  opts.n_layers = n_layers;
  opts.n_attrs = n_attrs;
  opts.n_objs = n_objs;
  opts.epsilon = 0.1;
  opts.topk = 2;
  opts.l2norm = true;
  opts.row_zscore = false;
  opts.cov_mode = "branch";
  PatchMemoryBank bank(opts);
  // 每个类生成 4 个 batch 的 patch
  for (int64_t cls = 0; cls < n_attrs; ++cls) {
    for (int64_t b = 0; b < 4; ++b) {
      auto ap = torch::randn({2, 1, 2, D}) * 0.05;
      if (cls == 0) ap = ap + torch::tensor({1.0f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f});
      else ap = ap + torch::tensor({0.f, 1.0f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f});
      auto op = torch::randn({2, 1, 2, D}) * 0.05;
      if (cls == 0) op = op + torch::tensor({0.f, 0.f, 1.0f, 0.f, 0.f, 0.f, 0.f, 0.f});
      else op = op + torch::tensor({0.f, 0.f, 0.f, 1.0f, 0.f, 0.f, 0.f, 0.f});
      auto al = torch::full({2}, cls, torch::dtype(torch::kLong));
      auto ol = torch::full({2}, cls, torch::dtype(torch::kLong));
      bank.update_batch(ap, op, al, ol);
    }
  }
  expect(bank.built(), "memory_bank: built 状态");
  auto pair = torch::tensor({{0, 0}, {0, 1}, {1, 0}, {1, 1}}, torch::dtype(torch::kLong));
  auto opts_f = torch::TensorOptions().dtype(torch::kFloat32);
  auto e1 = torch::tensor({1.0f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, opts_f);
  auto e3 = torch::tensor({0.f, 0.f, 1.0f, 0.f, 0.f, 0.f, 0.f, 0.f}, opts_f);
  auto q_a = torch::zeros({1, 1, 2, D}, opts_f);
  q_a.index_put_({0, 0, 0}, e1);
  q_a.index_put_({0, 0, 1}, e1);
  auto q_o = torch::zeros({1, 1, 2, D}, opts_f);
  q_o.index_put_({0, 0, 0}, e3);
  q_o.index_put_({0, 0, 1}, e3);
  auto [bias, valid] = bank.compute_logit_biases(q_a, q_o, pair, 1.0);
  expect(bias.sizes() == torch::IntArrayRef({1, 4}), "memory_bank: bias 形状");
  // pair (0,0) 应该得分最高
  auto argmax = bias.argmax(-1).item<int64_t>();
  expect(argmax == 0, "memory_bank: 同类 pair 得分最高 (argmax=0)");
}

void test_threshold_mask_cpu() {
  // 构造 [3, 2*4] 的 scores，验证 mask 平铺与 k 计算
  auto scores = torch::tensor({{1.f, 2.f, 3.f, 4.f, 0.f, 0.f, 0.f, 5.f},
                               {1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f},
                               {0.f, 10.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}});
  const int64_t n = 4;
  const int64_t B = 3;
  // CPU 回退逻辑（与 core.cpp 中相同）直接使用 torch 实现验证：跳过 kernel，
  // 这里只测试 CUDA kernel 路径（若不可用则跳过）
  if (!torch::cuda::is_available()) {
    std::cout << "[SKIP] threshold_mask (无 CUDA)" << std::endl;
    return;
  }
  auto s_gpu = scores.to(torch::kCUDA);
  torch::Tensor mask, k, degen;
  cuda_ops::last_layer_threshold_mask(mask, k, degen, s_gpu, n, 0.5, 1, 0.5, 1e-3);
  auto mask_cpu = mask.to(torch::kCPU);
  auto k_cpu = k.to(torch::kCPU);
  // 样本 0：末层 [0,0,0,5] min=0 max=5 → norm [0,0,0,1] count=1 → k=1
  // 样本 1：退化 → k = k_max = ceil(4*0.5)=2
  // 样本 2：末层 [0,0,0,0] → 退化 → k=2
  expect(k_cpu[0].item<int64_t>() == 1, "threshold_mask: 样本0 k=1");
  expect(k_cpu[1].item<int64_t>() == 2, "threshold_mask: 样本1 退化 k=2");
  expect(k_cpu[2].item<int64_t>() == 2, "threshold_mask: 样本2 退化 k=2");
  // 样本 0 选中末层位置 3，平铺到两层 → 位置 3 与 7
  expect(mask_cpu[0][3].item<bool>() && mask_cpu[0][7].item<bool>(),
         "threshold_mask: 样本0 mask 平铺正确");
  expect(!mask_cpu[0][0].item<bool>(), "threshold_mask: 样本0 未选位置为 false");
  // 样本 2：所有值相等，top-k 取前 k 个位置（0,1）
  expect(mask_cpu[2][0].item<bool>() && mask_cpu[2][1].item<bool>(),
         "threshold_mask: 样本2 平铺位置 0,1");
}

void test_quick_gelu() {
  if (!torch::cuda::is_available()) {
    std::cout << "[SKIP] quick_gelu (无 CUDA)" << std::endl;
    return;
  }
  auto x = torch::tensor(std::vector<float>{-2.f, 0.f, 1.f, 3.f}, torch::dtype(torch::kFloat32)
                                                    .device(torch::kCUDA)
                                                    .requires_grad(true));
  auto y = cuda_ops::quick_gelu(x);
  auto ref = x * torch::sigmoid(1.702 * x);
  expect((y - ref).abs().max().item<double>() < 1e-5, "quick_gelu 前向数值");
  auto loss = y.sum();
  loss.backward();
  auto grad = x.grad().clone();
  // 反向：d/dx = sig + x*1.702*sig*(1-sig)
  auto sig = torch::sigmoid(1.702 * x.detach());
  auto expect_grad = sig + x.detach() * 1.702 * sig * (1.0 - sig);
  expect((grad - expect_grad).abs().max().item<double>() < 1e-4, "quick_gelu 反向数值");
}

void test_l2_norm() {
  if (!torch::cuda::is_available()) {
    std::cout << "[SKIP] l2_norm (无 CUDA)" << std::endl;
    return;
  }
  auto x = torch::randn({4, 16}, torch::dtype(torch::kFloat32)
                                     .device(torch::kCUDA)
                                     .requires_grad(true));
  auto y = cuda_ops::l2_normalize_lastdim(x, 1e-8);
  auto ref = torch::nn::functional::normalize(
      x, torch::nn::functional::NormalizeFuncOptions().dim(-1).eps(1e-8));
  expect((y - ref).abs().max().item<double>() < 1e-5, "l2_norm 前向数值");
  auto w = torch::randn_like(y);
  auto g1 = torch::autograd::grad({y}, {x}, {w})[0];
  auto g2 = torch::autograd::grad({ref.detach() * 0 + torch::nn::functional::normalize(
      x, torch::nn::functional::NormalizeFuncOptions().dim(-1).eps(1e-8))}, {x}, {w})[0];
  expect((g1 - g2).abs().max().item<double>() < 1e-3, "l2_norm 反向数值");
}

void test_tokenizer() {
  std::string bpe;
  for (const char* cand : {
           "../clip_modules/bpe_simple_vocab_16e6.txt.gz",
           "clip_modules/bpe_simple_vocab_16e6.txt.gz",
           "/home/gysj_yzc/repo/QuadDec/clip_modules/bpe_simple_vocab_16e6.txt.gz"}) {
    if (std::filesystem::exists(cand)) { bpe = cand; break; }
  }
  if (bpe.empty()) {
    std::cout << "[SKIP] tokenizer (找不到 bpe 文件)" << std::endl;
    return;
  }
  SimpleTokenizer tok(bpe);
  auto ids = tok.encode_batch({"a photo of red dog", "a photo of x x"}, 8);
  expect(ids.size(0) == 2 && ids.size(1) == 8, "tokenizer: 输出形状");
  expect(ids[0][0].item<int64_t>() == 49406, "tokenizer: SOT=49406");
  // "a photo of red dog" 的 token：320= a, 1125= photo, 539= of
  expect(ids[0][1].item<int64_t>() == 320, "tokenizer: a=320");
  expect(ids[0][2].item<int64_t>() == 1125, "tokenizer: photo=1125");
  expect(ids[0][3].item<int64_t>() == 539, "tokenizer: of=539");
  expect(ids[1][4].item<int64_t>() == 343, "tokenizer: x=343");
  expect(ids[1][5].item<int64_t>() == 343, "tokenizer: x=343");
  expect(ids[1][6].item<int64_t>() == 49407, "tokenizer: EOT=49407");
}

void test_torch_io_roundtrip() {
  auto root = pick_dict();
  auto sd = pick_dict();
  sd->pairs.emplace_back(pick_string("w"), pick_tensor(torch::arange(6).reshape({2, 3})));
  root->pairs.emplace_back(pick_string("model_state_dict"), sd);
  root->pairs.emplace_back(pick_string("epoch"), pick_int(7));
  std::string tmp = "/tmp/quaddec_unit_test_roundtrip.pt";
  save_torch_file(tmp, root);
  auto loaded = load_torch_file(tmp);
  expect(loaded->is_dict(), "torch_io: 顶层为 dict");
  auto w = loaded->at("model_state_dict")->at("w")->as_tensor();
  expect(w.sizes() == torch::IntArrayRef({2, 3}), "torch_io: tensor 形状");
  expect(loaded->at("epoch")->as_int() == 7, "torch_io: 整数保留");
}

void test_criterion_loss() {
  // classification_loss 的 logit adjustment 正确性
  auto out = torch::randn({4, 3, 8}, torch::requires_grad());
  auto t_a = torch::randn({5, 8}, torch::requires_grad());
  auto t_o = torch::randn({5, 8}, torch::requires_grad());
  auto t_c = torch::randn({5, 8}, torch::requires_grad());
  auto al = torch::tensor({0, 1, 2, 3}, torch::dtype(torch::kLong));
  auto ol = torch::tensor({0, 1, 2, 3}, torch::dtype(torch::kLong));
  auto cl = torch::tensor({0, 1, 2, 3}, torch::dtype(torch::kLong));
  auto [la, lo, lc] = classification_loss(out, t_a, t_o, t_c, al, ol, cl, 0.07);
  expect(torch::isfinite(la).item<bool>() && torch::isfinite(lo).item<bool>() &&
             torch::isfinite(lc).item<bool>(),
         "criterion: loss 有限");
  (la + lo + lc).backward();
  expect(out.grad().abs().sum().item<double>() > 0, "criterion: 反向梯度非零");
}

}  // namespace

int main() {
  test_config();
  test_tensor_utils();
  test_memory_bank_math();
  test_threshold_mask_cpu();
  test_quick_gelu();
  test_l2_norm();
  test_tokenizer();
  test_torch_io_roundtrip();
  test_criterion_loss();
  if (g_failed > 0) {
    std::cout << "\n" << g_failed << " 个测试失败" << std::endl;
    return 1;
  }
  std::cout << "\n全部测试通过" << std::endl;
  return 0;
}
