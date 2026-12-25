// =============================================================================
//  训练主流程实现
// =============================================================================
#include "quaddec/training/trainer.h"

#include "quaddec/criterions/criterions.h"
#include "quaddec/data/data_loader.h"
#include "quaddec/data/dataset.h"
#include "quaddec/distributed/process_group.h"
#include "quaddec/models/model.h"
#include "quaddec/ops/memory_bank.h"
#include "quaddec/training/checkpoint.h"
#include "quaddec/training/engine.h"
#include "quaddec/training/evaluator.h"
#include "quaddec/training/fused_adamw.h"
#include "quaddec/utils/logger.h"
#include "quaddec/utils/run_log.h"
#include "quaddec/utils/tensor_utils.h"
#include "quaddec/utils/tokenizer.h"

#include <torch/optim/adamw.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDACachingAllocator.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <random>
#include <sstream>
#include <thread>

namespace quaddec {

namespace {

/// 构造 CLIP 文本骨架（用于词表静态嵌入，不依赖模型）。
std::unique_ptr<CLIP2> make_text_backbone(const Config& cfg,
                                          torch::Device device) {
  CLIP2::Options bopts;
  bopts.clip_arch = cfg.get_string("clip_arch", "ViT-L/14");
  bopts.clip_weight_path = cfg.get_string("clip_weight_path", "");
  bopts.layer_indices = cfg.get_int_list("layer_indices", {-1});
  bopts.visual_finetune_method = "none";
  bopts.text_finetune_method = cfg.get_string("text_finetune_method", "none");
  bopts.vocab_text_chunk_size = cfg.get_int("vocab_text_chunk_size", 1024);
  bopts.use_prompt_amp = cfg.get_bool("use_prompt_amp", false);
  bopts.prompt_amp_dtype = cfg.get_string("prompt_amp_dtype", "float16");
  bopts.attr_dropout = cfg.get_double("attr_dropout", 0.0);
  return std::make_unique<CLIP2>(bopts, "backbone", device);
}

/// 构建词表静态文本嵌入（rank 0 计算，广播到所有 rank）。
/// 先确保 CLIP2 已绑定词表（set_text_vocab），调用其 encode_vocab_text_features。
void build_and_sync_vocab_embeddings(
    ModelBase& model, const Vocab& vocab, torch::Device device,
    Comm& comm, int rank,
    torch::Tensor& t_a, torch::Tensor& t_o, torch::Tensor& t_c) {
  auto& clip = model.backbone();
  // 已有词表绑定：model_bind_vocab 已调用
  int64_t n_a = vocab.num_attrs();
  int64_t n_o = vocab.num_objs();
  int64_t n_p = vocab.num_all_pairs();
  int64_t dim = clip.dim();
  if (rank == 0) {
    CLIP2::VocabText vt = clip.encode_vocab_text_features(
        vocab.all_id_pair.to(device), /*training_mode=*/false, /*with_grad=*/false);
    t_a = vt.t_a.detach().to(torch::kFloat32).to(device).contiguous();
    t_o = vt.t_o.detach().to(torch::kFloat32).to(device).contiguous();
    t_c = vt.t_c.detach().to(torch::kFloat32).to(device).contiguous();
  } else {
    t_a = torch::empty({n_a, dim}, torch::TensorOptions().dtype(torch::kFloat32).device(device));
    t_o = torch::empty({n_o, dim}, torch::TensorOptions().dtype(torch::kFloat32).device(device));
    t_c = torch::empty({n_p, dim}, torch::TensorOptions().dtype(torch::kFloat32).device(device));
  }
  if (comm.world_size() > 1) {
    comm.broadcast(t_a, 0);
    comm.broadcast(t_o, 0);
    comm.broadcast(t_c, 0);
  }
}

std::string checkpoint_path(const Config& cfg, const std::string& name) {
  std::string ds = std::filesystem::path(cfg.get_string("dataset", ""))
                       .filename().string();
  std::string ow = cfg.get_bool("ow", false) ? "open_world" : "close_world";
  return (std::filesystem::path(cfg.get_string("output_dir", "./output")) /
          "checkpoint" / ds / ow / name).string();
}

/// 构建融合 AdamW 优化器。
std::unique_ptr<FusedAdamW> build_optimizer(
    const std::vector<torch::Tensor>& params, double lr, double wd) {
  return std::make_unique<FusedAdamW>(params, lr, wd);
}

struct EpochLoopConfig {
  double lr = 5e-5;
  double weight_decay = 1e-5;
  double step_size = 5;
  double gamma = 0.5;
  std::string lr_schedule = "step";
  double cosine_T_max = 10;
  double cosine_eta_min = 0.0;

  static EpochLoopConfig from_cfg(const Config& cfg, double base_lr,
                                  double base_wd) {
    EpochLoopConfig c;
    c.lr = base_lr;
    c.weight_decay = base_wd;
    c.step_size = cfg.get_double("step_size", 5.0);
    c.gamma = cfg.get_double("gamma", 0.5);
    c.lr_schedule = cfg.get_string("lr_schedule", "step");
    c.cosine_T_max = cfg.get_double("cosine_T_max", cfg.get_int("epochs", 10));
    c.cosine_eta_min = cfg.get_double("cosine_eta_min", base_lr * 0.01);
    return c;
  }
};

void step_scheduler(FusedAdamW& opt, const EpochLoopConfig& c,
                    int64_t epoch_done) {
  if (c.lr_schedule == "cosine") {
    double t = static_cast<double>(std::min<int64_t>(epoch_done, (int64_t)c.cosine_T_max));
    double lr = c.cosine_eta_min +
                (c.lr - c.cosine_eta_min) * 0.5 * (1.0 + std::cos(M_PI * t / c.cosine_T_max));
    opt.set_lr(lr);
  } else {
    int64_t step = static_cast<int64_t>(epoch_done / std::max(1.0, c.step_size));
    double lr = c.lr * std::pow(c.gamma, static_cast<double>(step));
    opt.set_lr(lr);
  }
}

}  // namespace

void prepare_config(Config& cfg, const std::string& config_path) {
  cfg.set_string("_config_path", config_path);
  std::string arch = cfg.get_string("clip_arch", "ViT-L/14");
  cfg.set_int("dim", arch == "ViT-B/32" ? 512 : 768);
  // 将 model_name 对应的子配置提升到顶层
  cfg.promote_model_section(cfg.get_string("model_name", "core"));
  RunPaths paths = prepare_run_dir();
  cfg.set_string("output_dir", paths.output_dir.string());
  std::string resume = cfg.get_string("resume", "");
  if (!resume.empty()) {
    cfg.set_string("resume", resolve_output_path(resume));
  }
  std::string ckpt = cfg.get_string("checkpoint", "");
  if (!ckpt.empty()) cfg.set_string("checkpoint", resolve_output_path(ckpt));
  std::string mb_ckpt = cfg.get_string("memory_bank_ckpt", "");
  if (!mb_ckpt.empty()) cfg.set_string("memory_bank_ckpt", resolve_output_path(mb_ckpt));
}

// -----------------------------------------------------------------------------
//  多 rank 参数一致性：把 rank 0 的模型参数/缓冲区广播到所有 rank。
//
//  C++ 训练在单进程内启动多个线程，每个线程独立构造模型（LRPM / heads /
//  query 等随机初始化参数彼此不同）。数据并行的前提是各 rank 初始权重一致，
//  否则梯度平均无意义且评估时各 rank 预测不同。放在 bind_vocab / to(device)
//  之后调用。
// -----------------------------------------------------------------------------
void broadcast_model_state(ModelBase& model, Comm& comm) {
  if (comm.world_size() <= 1) return;
  torch::NoGradGuard no_grad;
  const auto device = model.trainable_parameters().empty()
                          ? torch::Device(torch::kCPU)
                          : model.trainable_parameters()[0].device();
  if (!device.is_cuda()) return;
  // 分块打包广播，避免一次性拼接 ~2.3GB 缓冲造成显存峰值
  const int64_t chunk_elems = 16LL * 1024 * 1024;  // 64MB float32
  std::vector<torch::Tensor> items;
  for (auto& kv : model.named_state()) {
    if (kv.second.defined() && kv.second.is_cuda()) items.push_back(kv.second);
  }
  std::vector<torch::Tensor> chunk_items;
  int64_t chunk_len = 0;
  auto flush = [&]() {
    if (chunk_items.empty()) return;
    auto buf = torch::empty({chunk_len}, torch::TensorOptions()
                                             .dtype(torch::kFloat32)
                                             .device(device));
    int64_t off = 0;
    for (auto& t : chunk_items) {
      auto tf = t.detach().to(torch::kFloat32).reshape({-1});
      buf.narrow(0, off, tf.numel()).copy_(tf);
      off += tf.numel();
    }
    comm.broadcast(buf, 0);
    off = 0;
    for (auto& t : chunk_items) {
      auto tf = t.detach().to(torch::kFloat32).reshape({-1});
      t.copy_(buf.narrow(0, off, tf.numel()).view(t.sizes()).to(t.dtype()));
      off += tf.numel();
    }
    chunk_items.clear();
    chunk_len = 0;
  };
  for (auto& t : items) {
    int64_t n = t.numel();
    if (n > chunk_elems) {
      // 超大张量单独广播
      flush();
      auto flat = t.detach().to(torch::kFloat32).contiguous();
      comm.broadcast(flat, 0);
      t.copy_(flat.to(t.dtype()));
      continue;
    }
    if (chunk_len + n > chunk_elems) flush();
    chunk_items.push_back(t);
    chunk_len += n;
  }
  flush();
  comm.barrier();
}

// -----------------------------------------------------------------------------
//  run_train：多线程训练
// -----------------------------------------------------------------------------
namespace {

void train_worker(int rank, int world_size, const Config& cfg,
                  const std::string& nccl_uid, std::atomic<bool>* failed,
                  std::string* error_msg) {
  try {
    // 每个线程绑定自己的 CUDA 设备（调用方已通过 CUDA_VISIBLE_DEVICES 映射）
    cudaSetDevice(rank);
    torch::Device device(torch::kCUDA, rank);
    Comm comm(rank, world_size, nccl_uid);
    Logger& logger = Logger::instance();
    const std::string rank_prefix = std::to_string(rank);
    const bool is_main = rank == 0;

    // 数据集
    auto [train_ds, eval_ds] = make_dataset(
        cfg.get_string("dataset_name", "C_GQA"), cfg.get_string("dataset", ""),
        cfg.get_string("train_split", "train"), cfg.get_string("eval_split", "val"),
        cfg.get_bool("ow", false));
    if (is_main) {
      const auto& v = eval_ds->vocab();
      std::ostringstream os;
      os << "train_pair set size: " << v.train_pair.id2str.size() << "\n"
         << "all_pair set size: " << v.all_pair.id2str.size() << "\n"
         << "train data number: " << train_ds->samples("train").size() << "\n"
         << "val data number: " << eval_ds->samples(cfg.get_string("eval_split", "val")).size();
      logger.log(LogLevel::Info, os.str());
    }

    // 加载模型（多卡各持一份副本，参数一致由相同种子 + 同权重保证）
    auto model = make_model(cfg);
    // 绑定词表（需要在 encode 前；在 to(device) 之前绑定可保证 prompt_tuner
    // 参数与主干权重处于同一设备）
    // 构造 tokenizer（每个 rank 独立）
    std::string bpe_path;
    {
      const char* env = std::getenv("QUADDEC_BPE_PATH");
      if (env) bpe_path = env;
      else {
        for (const char* cand : {
                 "../clip_modules/bpe_simple_vocab_16e6.txt.gz",
                 "clip_modules/bpe_simple_vocab_16e6.txt.gz",
                 "/home/gysj_yzc/repo/QuadDec/clip_modules/bpe_simple_vocab_16e6.txt.gz"}) {
          if (std::filesystem::exists(cand)) { bpe_path = cand; break; }
        }
      }
    }
    if (bpe_path.empty()) throw std::runtime_error("找不到 bpe 词表文件");
    SimpleTokenizer tokenizer(bpe_path);
    model->bind_vocab(eval_ds->vocab(), tokenizer);
    model->to(device);

    // 静态词表文本嵌入
    // 各 rank 随机初始化可能不同：从 rank 0 广播参数，保证数据并行前提
    broadcast_model_state(*model, comm);

    torch::Tensor t_a, t_o, t_c;
    build_and_sync_vocab_embeddings(*model, eval_ds->vocab(), device, comm, rank,
                                    t_a, t_o, t_c);
    train_ds->set_vocab_embeddings(t_a, t_o, t_c);
    eval_ds->set_vocab_embeddings(t_a, t_o, t_c);
    model->set_vocab_embeddings(t_a, t_o, t_c);

    // 评估器与 DataLoader
    Evaluator evaluator(eval_ds->vocab(), eval_ds->seen_mask, eval_ds->close_mask,
                        cfg, device);
    evaluator.set_vocab_embeddings(t_a, t_o, t_c);

    int local_bs = std::max<int>(1, cfg.get_int("B", 16) / world_size);
    int local_workers = std::max<int>(0, cfg.get_int("num_workers", 8) / world_size);
    uint64_t seed = 1234;

    const bool use_amp = cfg.get_bool("use_amp", false);
    torch::ScalarType amp_dtype = torch::kFloat16;

    // ------------------------------------------------------------------
    //  Stage 1（只对 CORE 且 stage1_epochs > 0）
    // ------------------------------------------------------------------
    const int64_t stage1_epochs = cfg.get_int("stage1_epochs", 0);
    const bool has_stage1 = stage1_epochs > 0 && model->model_name() == "core";
    // Python train.py：Stage 1 关闭 prompt 词表重编码（text_finetune_method
    // 临时设为 "none"，静态 buffer 已含 prompt 特征，省显存与算力）。
    const std::string orig_text_method =
        cfg.get_string("text_finetune_method", "none");
    if (has_stage1) {
      model->backbone().set_text_finetune_method("none");
      model->freeze_for_stage1();
      auto s1_params = model->trainable_parameters();
      if (is_main) {
        int64_t n_train = model->num_parameters(true);
        int64_t n_total = model->num_parameters(false);
        std::ostringstream os;
        os << "Stage 1: frozen " << (n_total - n_train) << "/" << n_total
           << " params, trainable: " << n_train;
        logger.log(LogLevel::Info, os.str());
      }
      auto opt_cfg = EpochLoopConfig::from_cfg(
          cfg, cfg.get_double("stage1_lr", 1e-4),
          cfg.get_double("stage1_weight_decay", 1e-5));
      auto optimizer = build_optimizer(s1_params, opt_cfg.lr, opt_cfg.weight_decay);
      auto criterion = std::make_shared<CORECriterion>(cfg);
      criterion->set_vocab_embeddings(train_ds->vocab_embed_train[0],
                                      train_ds->vocab_embed_train[1],
                                      train_ds->vocab_embed_train[2]);
      criterion->set_stage("stage1");
      DataLoader train_loader(train_ds, local_bs, local_workers, true, true, seed);
      train_loader.set_distributed(rank, world_size);
      DataLoader eval_loader(eval_ds, local_bs, local_workers, false, false, seed);
      eval_loader.set_distributed(rank, world_size);

      std::map<std::string, double> best_s1_metric;
      std::map<std::string, std::vector<double>> s1_history;
      int64_t eval_freq = std::max<int64_t>(1, cfg.get_int("eval_freq", 5));

      for (int64_t E = 0; E < stage1_epochs; ++E) {
        model->set_stage("stage1");
        auto avg_loss = train_one_epoch(*model, *criterion, *optimizer, train_loader,
                                        comm, cfg, static_cast<int>(E), rank_prefix,
                                        amp_dtype, use_amp);
        step_scheduler(*optimizer, opt_cfg, E + 1);
        if (is_main) {
          for (const auto& kv : avg_loss) s1_history[kv.first].push_back(kv.second);
        }
        if ((E + 1) % eval_freq == 0 || (E + 1) == stage1_epochs) {
          auto stats = stage1_evaluate(*model, evaluator, eval_loader, comm, cfg,
                                       rank, std::to_string(E + 1),
                                       /*epoch=*/E);
          // 广播是否改进
          bool improved = false;
          if (is_main && stats.metrics.count("o_head_acc")) {
            double v = stats.metrics.at("o_head_acc");
            if (best_s1_metric.empty() ||
                v > best_s1_metric.at("o_head_acc")) {
              best_s1_metric["o_head_acc"] = v;
              improved = true;
            }
          }
          if (world_size > 1) {
            auto t = torch::tensor({improved ? 1 : 0}, torch::TensorOptions()
                                                          .dtype(torch::kInt64)
                                                          .device(device));
            comm.broadcast(t, 0);
            improved = t.cpu().item<int64_t>() > 0;
          }
          if (improved && is_main) {
            // 仅 rank 0 写盘：多 rank 并发写同一文件会损坏归档
            CheckpointMeta meta;
            meta.epoch = E;
            meta.best_metric = best_s1_metric;
            meta.loss_history = s1_history;
            save_checkpoint(checkpoint_path(cfg, "stage1_best.pth"), *model, meta);
          }
        }
      }
      // 清理：先 barrier 确保 rank 0 写完 stage1_best.pth，其它 rank 再读取
      c10::cuda::CUDACachingAllocator::emptyCache();
      comm.barrier();
      comm.barrier();
      // 重新加载 Stage 1 权重（若存在）到模型
      std::string s1_path = checkpoint_path(cfg, "stage1_best.pth");
      if (std::filesystem::exists(s1_path)) {
        auto ckpt = load_checkpoint(s1_path);
        auto [loaded, skipped] = apply_state_dict(*model, ckpt.state_dict);
        if (is_main) {
          std::ostringstream os;
          os << "Stage 2: loaded " << loaded << " keys from " << s1_path
             << " (skipped " << skipped << ")";
          logger.log(LogLevel::Info, os.str());
        }
      }
      // 恢复 Stage 2 状态：prompt 词表重编码恢复为配置值 + 可训练参数恢复
      model->backbone().set_text_finetune_method(orig_text_method);
      model->restore_stage2_trainable();
      broadcast_model_state(*model, comm);
    }

    // ------------------------------------------------------------------
    //  Stage 2 准备
    // ------------------------------------------------------------------
    model->set_stage("stage2");
    // 确保所有非冻结参数可训练（若之前 Stage 1 有冻结操作，此处不做显式解冻，
    // 依赖 CORE 在 Stage 2 重新设 requires_grad —— 由 freeze_for_stage1 的反向
    // 操作保证；为保证正确性，Stage 1 结束时会重设）
    if (has_stage1) {
      // 已在 Stage 1 结束时调用 restore_stage2_trainable()
    }

    auto criterion = make_criterion(cfg);
    criterion->set_vocab_embeddings(train_ds->vocab_embed_train[0],
                                    train_ds->vocab_embed_train[1],
                                    train_ds->vocab_embed_train[2]);
    if (auto core_c = std::dynamic_pointer_cast<CORECriterion>(criterion)) {
      core_c->set_stage("stage2");
      double tau = cfg.get_double("logit_adj_tau", 0.0);
      if (tau > 0.0) {
        auto labels = train_ds->all_labels();
        int64_t n_a = eval_ds->vocab().num_attrs();
        int64_t n_o = eval_ds->vocab().num_objs();
        int64_t n_p = eval_ds->vocab().num_train_pairs();
        auto freq_tensor = [](const std::vector<int64_t>& labels, int64_t n) {
          auto counts = torch::zeros({n}, torch::dtype(torch::kFloat32));
          for (auto l : labels) counts[l] += 1.0f;
          return counts / counts.sum();
        };
        auto fa = freq_tensor(labels.attr_label, n_a);
        auto fo = freq_tensor(labels.obj_label, n_o);
        auto fc = freq_tensor(labels.pair_label, n_p);
        core_c->set_logit_adjustment(fa, fo, fc, tau);
      }
    } else if (auto cspq_c = std::dynamic_pointer_cast<CSPQCriterion>(criterion)) {
      std::vector<std::string> tnames =
          cfg.get_string_list("attr_type_names", {});
      auto type_ids = build_attr_type_ids(eval_ds->vocab().attr.id2str, tnames,
                                          cfg.get_string("attr_type_map", ""));
      cspq_c->set_attr_type_ids(type_ids);
    }

    auto trainable = model->trainable_parameters();
    double base_lr = cfg.get_double("lr", 5e-5);
    double base_wd = cfg.get_double("weight_decay", 1e-5);
    auto opt_cfg = EpochLoopConfig::from_cfg(cfg, base_lr, base_wd);
    auto optimizer = build_optimizer(trainable, opt_cfg.lr, opt_cfg.weight_decay);

    // 训练期记忆库
    std::unique_ptr<PatchMemoryBank> memory_bank;
    c10::optional<torch::Tensor> train_id_pair = c10::nullopt;
    if (cfg.get_bool("memory_bank_train", false) &&
        cfg.get_bool("use_memory_bank", false) &&
        model->model_name() == "core") {
      auto opts = memory_bank_options_from_cfg(
          cfg, static_cast<int64_t>(eval_ds->vocab().num_attrs()),
          static_cast<int64_t>(eval_ds->vocab().num_objs()),
          static_cast<int64_t>(cfg.get_int_list("layer_indices", {-1}).size()),
          cfg.get_int_list("layer_indices", {-1}));
      opts.refresh_every = cfg.get_int("memory_bank_train_refresh_every", 20);
      memory_bank = std::make_unique<PatchMemoryBank>(opts);
      train_id_pair = eval_ds->vocab().train_id_pair.to(device);
    }

    DataLoader train_loader(train_ds, local_bs, local_workers, true, true, seed);
    train_loader.set_distributed(rank, world_size);
    DataLoader eval_loader(eval_ds, local_bs, local_workers, false, false, seed);
    eval_loader.set_distributed(rank, world_size);

    // 续训
    int64_t start_epoch = 0;
    std::map<std::string, double> best_metric;
    std::map<std::string, std::vector<double>> history;
    std::string resume = cfg.get_string("resume", "");
    if (!resume.empty() && std::filesystem::exists(resume)) {
      if (is_main) logger.log(LogLevel::Info, "Loading checkpoint from " + resume);
      auto ckpt = load_checkpoint(resume);
      auto [loaded, skipped] = apply_state_dict(*model, ckpt.state_dict);
      start_epoch = ckpt.meta.epoch + 1;
      best_metric = ckpt.meta.best_metric;
      history = ckpt.meta.loss_history;
      if (is_main) {
        std::ostringstream os;
        os << "Resume: loaded " << loaded << " tensors, skipped " << skipped
           << ", start_epoch=" << start_epoch;
        logger.log(LogLevel::Info, os.str());
      }
    }

    const int64_t epochs = cfg.get_int("epochs", 10);
    const int64_t eval_freq = std::max<int64_t>(1, cfg.get_int("eval_freq", 5));
    const int64_t save_freq = std::max<int64_t>(1, cfg.get_int("save_freq", 100));

    for (int64_t E = start_epoch; E < epochs; ++E) {
      auto avg_loss = train_one_epoch(
          *model, *criterion, *optimizer, train_loader, comm, cfg,
          static_cast<int>(E), rank_prefix, amp_dtype, use_amp,
          memory_bank.get(), train_id_pair);
      step_scheduler(*optimizer, opt_cfg, E + 1);
      if (is_main) {
        for (const auto& kv : avg_loss) history[kv.first].push_back(kv.second);
        if (!avg_loss.empty()) {
          double total = avg_loss.count("total_loss") ? avg_loss.at("total_loss") : 0.0;
          std::ostringstream os;
          os << "--- Train Epoch: [" << E << "] ---\n"
             << "    Avg Loss: " << total;
          logger.log(LogLevel::Info, os.str());
        }
      }

      if ((E + 1) % eval_freq == 0 || (E + 1) == epochs) {
        if (memory_bank) memory_bank->sync_stats(&comm);
        auto stats = evaluate(*model, evaluator, eval_loader, comm, cfg, rank,
                              std::to_string(E + 1),
                              eval_ds->vocab().all_id_pair, memory_bank.get(),
                              /*epoch=*/E);
        if (is_main) {
          std::ostringstream os;
          auto fmt4 = [](double v) {
            std::ostringstream o;
            o.setf(std::ios::fixed);
            o.precision(4);
            o << v;
            return o.str();
          };
          os << "--- Evaluation ---\n    AUC: " << fmt4(stats.at("AUC"))
             << "\n    HM: " << fmt4(stats.at("HM"))
             << "\n    Seen: " << fmt4(stats.at("Seen"))
             << "\n    Unseen: " << fmt4(stats.at("Unseen"))
             << "\n    Attr Acc: " << fmt4(stats.at("a_acc"))
             << "\n    Obj Acc: " << fmt4(stats.at("o_acc"))
             << "\n    Attr Head Acc: " << fmt4(stats.at("a_head_acc"))
             << "\n    Obj Head Acc: " << fmt4(stats.at("o_head_acc"))
             << "\n    Comp Head Acc: " << fmt4(stats.at("c_head_acc"))
             << "\n    CLS Head Acc: " << fmt4(stats.at("cls_head_acc"));
          logger.log(LogLevel::Info, os.str());
          // 保存最佳
          if (best_metric.empty()) {
            best_metric = stats.metrics;
          } else {
            for (const auto& kv : stats.metrics) {
              if (kv.second > best_metric[kv.first]) best_metric[kv.first] = kv.second;
            }
          }
          CheckpointMeta meta;
          meta.epoch = E;
          meta.best_metric = best_metric;
          meta.loss_history = history;
          save_checkpoint(checkpoint_path(cfg, "checkpoint_best.pth"), *model, meta);
        }
        if (memory_bank && is_main) {
          save_memory_bank_file(checkpoint_path(cfg, "memory_bank.pth"),
                                *memory_bank, E);
        }
      }
      if ((E + 1) % save_freq == 0 || (E + 1) == epochs) {
        if (is_main) {
          CheckpointMeta meta;
          meta.epoch = E;
          meta.best_metric = best_metric;
          meta.loss_history = history;
          save_checkpoint(checkpoint_path(cfg, "checkpoint_epoch_" + std::to_string(E) + ".pth"),
                          *model, meta);
        }
      }
      comm.barrier();
    }
    if (memory_bank && is_main) {
      logger.log(LogLevel::Info, memory_bank->summary());
    }
  } catch (const std::exception& e) {
    failed->store(true);
    if (error_msg) *error_msg = e.what();
    Logger::instance().log(LogLevel::Error,
                           std::string("train_worker error: ") + e.what());
  }
}

}  // namespace

int run_train(const Config& cfg) {
  auto paths = prepare_run_dir();
  Logger::instance().init("quaddec_train", paths.root.string(), "train.log", true,
                          paths.run_log.string());
  std::string gpus = cfg.get_string("gpus", "0");
  // 解析 gpus 列表（"0,1" → 2 卡）并设置可见设备
  std::vector<int> gpu_ids;
  {
    std::istringstream is(gpus);
    std::string tok;
    while (std::getline(is, tok, ',')) {
      if (tok.empty()) continue;
      try { gpu_ids.push_back(std::stoi(tok)); } catch (...) {}
    }
    if (gpu_ids.empty()) gpu_ids.push_back(0);
  }
  int world_size = static_cast<int>(gpu_ids.size());
  std::string nccl_uid;
  if (world_size > 1) nccl_uid = Comm::make_unique_id();
  std::atomic<bool> failed{false};
  std::string error_msg;
  // 将 gpu_ids 传入 cfg 附加字段（复用 gpus 原字段会被 cfg 内消费）
  Config worker_cfg = cfg;
  worker_cfg.set_string("_gpu_id_list", gpus);
  if (world_size == 1) {
    train_worker(0, 1, worker_cfg, nccl_uid, &failed, &error_msg);
  } else {
    std::vector<std::thread> threads;
    for (int r = 0; r < world_size; ++r) {
      threads.emplace_back(train_worker, r, world_size, worker_cfg, nccl_uid,
                           &failed, &error_msg);
    }
    for (auto& t : threads) t.join();
  }
  if (failed.load()) {
    std::cerr << "训练失败: " << error_msg << std::endl;
    return 1;
  }
  return 0;
}

}  // namespace quaddec

// =============================================================================
//  run_test：评估入口
// =============================================================================
namespace quaddec {

namespace {

void test_worker(int rank, int world_size, const Config& cfg,
                 const std::string& nccl_uid, std::atomic<bool>* failed,
                 std::string* error_msg) {
  try {
    cudaSetDevice(rank);
    torch::Device device(torch::kCUDA, rank);
    Comm comm(rank, world_size, nccl_uid);
    Logger& logger = Logger::instance();
    const bool is_main = rank == 0;

    auto [train_ds, eval_ds] = make_dataset(
        cfg.get_string("dataset_name", "C_GQA"), cfg.get_string("dataset", ""),
        cfg.get_string("train_split", "train"), cfg.get_string("eval_split", "val"),
        cfg.get_bool("ow", false));

    auto model = make_model(cfg);
    std::string bpe_path;
    {
      const char* env = std::getenv("QUADDEC_BPE_PATH");
      if (env) bpe_path = env;
      else {
        for (const char* cand : {
                 "../clip_modules/bpe_simple_vocab_16e6.txt.gz",
                 "clip_modules/bpe_simple_vocab_16e6.txt.gz",
                 "/home/gysj_yzc/repo/QuadDec/clip_modules/bpe_simple_vocab_16e6.txt.gz"}) {
          if (std::filesystem::exists(cand)) { bpe_path = cand; break; }
        }
      }
    }
    SimpleTokenizer tokenizer(bpe_path);
    model->bind_vocab(eval_ds->vocab(), tokenizer);
    model->to(device);

    torch::Tensor t_a, t_o, t_c;
    build_and_sync_vocab_embeddings(*model, eval_ds->vocab(), device, comm, rank,
                                    t_a, t_o, t_c);
    eval_ds->set_vocab_embeddings(t_a, t_o, t_c);
    model->set_vocab_embeddings(t_a, t_o, t_c);

    Evaluator evaluator(eval_ds->vocab(), eval_ds->seen_mask, eval_ds->close_mask,
                        cfg, device);
    evaluator.set_vocab_embeddings(t_a, t_o, t_c);

    // 加载 checkpoint
    std::string ckpt_path = cfg.get_string("checkpoint", "");
    if (!ckpt_path.empty() && std::filesystem::exists(ckpt_path)) {
      if (is_main) logger.log(LogLevel::Info, "Loading checkpoint from " + ckpt_path);
      auto ckpt = load_checkpoint(ckpt_path);
      auto [loaded, skipped] = apply_state_dict(*model, ckpt.state_dict);
      if (is_main) {
        std::ostringstream os;
        os << "Checkpoint: loaded " << loaded << " tensors, skipped " << skipped;
        logger.log(LogLevel::Info, os.str());
      }
    }

    // 训练期记忆库：默认复用同目录 memory_bank.pth
    std::unique_ptr<PatchMemoryBank> memory_bank;
    Config test_cfg = cfg;
    if (test_cfg.get_bool("memory_bank_train", false) &&
        test_cfg.get_string("memory_bank_ckpt", "").empty() && !ckpt_path.empty()) {
      std::filesystem::path mbp = std::filesystem::path(ckpt_path).parent_path() / "memory_bank.pth";
      if (std::filesystem::exists(mbp)) {
        test_cfg.set_string("memory_bank_ckpt", mbp.string());
        if (is_main) logger.log(LogLevel::Info, "Using training-time memory bank: " + mbp.string());
      }
    }
    if (test_cfg.get_bool("use_memory_bank", false) &&
        model->model_name() == "core") {
      auto opts = memory_bank_options_from_cfg(
          test_cfg, static_cast<int64_t>(eval_ds->vocab().num_attrs()),
          static_cast<int64_t>(eval_ds->vocab().num_objs()),
          static_cast<int64_t>(test_cfg.get_int_list("layer_indices", {-1}).size()),
          test_cfg.get_int_list("layer_indices", {-1}));
      opts.refresh_every = test_cfg.get_int("memory_bank_refresh_every", 1);
      memory_bank = std::make_unique<PatchMemoryBank>(opts);
      std::string mb_ckpt = test_cfg.get_string("memory_bank_ckpt", "");
      if (!mb_ckpt.empty() && std::filesystem::exists(mb_ckpt)) {
        load_memory_bank_file(mb_ckpt, *memory_bank);
        if (is_main) logger.log(LogLevel::Info, memory_bank->summary());
      }
    }

    int local_bs = std::max<int>(1, cfg.get_int("B", 16) / world_size);
    int local_workers = std::max<int>(0, cfg.get_int("num_workers", 8) / world_size);
    DataLoader eval_loader(eval_ds, local_bs, local_workers, false, false, 1234);
    eval_loader.set_distributed(rank, world_size);

    auto stats = evaluate(*model, evaluator, eval_loader, comm, test_cfg, rank, "val",
                          eval_ds->vocab().all_id_pair, memory_bank.get());
    if (is_main) {
      std::ostringstream os;
      auto fmt4 = [](double v) {
        std::ostringstream o;
        o.setf(std::ios::fixed);
        o.precision(4);
        o << v;
        return o.str();
      };
      os << "--- Evaluation ---\n"
         << "    AUC: " << fmt4(stats.at("AUC")) << "\n"
         << "    HM: " << fmt4(stats.at("HM")) << "\n"
         << "    Seen: " << fmt4(stats.at("Seen")) << "\n"
         << "    Unseen: " << fmt4(stats.at("Unseen")) << "\n"
         << "    Attr Acc: " << fmt4(stats.at("a_acc")) << "\n"
         << "    Obj Acc: " << fmt4(stats.at("o_acc")) << "\n"
         << "    Attr Head Acc: " << fmt4(stats.at("a_head_acc")) << "\n"
         << "    Obj Head Acc: " << fmt4(stats.at("o_head_acc")) << "\n"
         << "    Comp Head Acc: " << fmt4(stats.at("c_head_acc")) << "\n"
         << "    CLS Head Acc: " << fmt4(stats.at("cls_head_acc"));
      logger.log(LogLevel::Info, os.str());
    }
  } catch (const std::exception& e) {
    failed->store(true);
    if (error_msg) *error_msg = e.what();
    Logger::instance().log(LogLevel::Error, std::string("test_worker error: ") + e.what());
  }
}

}  // namespace

int run_test(const Config& cfg) {
  auto paths = prepare_run_dir();
  Logger::instance().init("quaddec_test", paths.root.string(), "test.log", true,
                          paths.run_log.string());
  std::string gpus = cfg.get_string("gpus", "0");
  std::vector<int> gpu_ids;
  {
    std::istringstream is(gpus);
    std::string tok;
    while (std::getline(is, tok, ',')) {
      if (tok.empty()) continue;
      try { gpu_ids.push_back(std::stoi(tok)); } catch (...) {}
    }
    if (gpu_ids.empty()) gpu_ids.push_back(0);
  }
  int world_size = static_cast<int>(gpu_ids.size());
  std::string nccl_uid;
  if (world_size > 1) nccl_uid = Comm::make_unique_id();
  std::atomic<bool> failed{false};
  std::string error_msg;
  Config worker_cfg = cfg;
  if (world_size == 1) {
    test_worker(0, 1, worker_cfg, nccl_uid, &failed, &error_msg);
  } else {
    std::vector<std::thread> threads;
    for (int r = 0; r < world_size; ++r) {
      threads.emplace_back(test_worker, r, world_size, worker_cfg, nccl_uid,
                           &failed, &error_msg);
    }
    for (auto& t : threads) t.join();
  }
  if (failed.load()) {
    std::cerr << "评估失败: " << error_msg << std::endl;
    return 1;
  }
  return 0;
}

}  // namespace quaddec
