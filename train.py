import os
import copy
from collections import defaultdict

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.data.distributed import DistributedSampler
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
    BackwardPrefetch,
    CPUOffload,
    FullStateDictConfig,
    StateDictType,
    ShardingStrategy,
)
from torch.nn.parallel import DistributedDataParallel as DDP
if torch.__version__ >= "2.4.0": from torch.amp import GradScaler
else:                            from torch.cuda.amp import GradScaler

from model import CORE, CSPQ
from utils import (
    get_logger,
    load_matching_state_dict,
    load_yaml,
    plot_loss_history,
    worker_loader_kwargs,
)
from utils.engine import train_one_epoch, evaluate, stage1_evaluate
from utils.runlog import (
    get_run_id,
    get_run_paths,
    prepare_run_dir,
    resolve_output_path,
)
from utils.run_summary import append_run_summary

from utils.criterions.core_criterion import CORECriterion
from utils.criterions.cspq_criterion import CSPQCriterion

from utils.attr_types import build_attr_type_ids
from utils.evaluator import EVAL_METRIC_KEYS, SetEvaluator
from utils.vocab_clip import build_and_sync_vocab_text_embeddings
from dataset import make_dataset

# 统一运行目录：log/<git 分支>/（或由 QUADDEC_RUN_DIR 指定）。
# engine 的 logger 在 import 时创建，因此批量脚本必须在解释器启动前设置
# QUADDEC_RUN_DIR / QUADDEC_RUN_ID 等环境变量。
RUN_PATHS = prepare_run_dir()
logger = get_logger(__name__, RUN_PATHS.root, "run.log")


def setup(rank, world_size):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "12355"

    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)


def _make_adamw(params, lr, weight_decay):
    """AdamW 构造：CUDA 可用时优先 fused=True（单次多张量融合 kernel，
    实测 optimizer.step() 22ms -> ~1.5ms），不支持的环境回退到默认实现。
    数值与默认 AdamW 一致（decoupled weight decay，相同超参/状态格式）。
    """
    if torch.cuda.is_available():
        try:
            return optim.AdamW(
                params, lr=lr, weight_decay=weight_decay, fused=True)
        except (RuntimeError, TypeError, ValueError):
            pass
    return optim.AdamW(params, lr=lr, weight_decay=weight_decay)

def setup_optimizer(model, cfg):
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = _make_adamw(params, float(cfg.lr), float(cfg.weight_decay))

    lr_schedule = cfg.get("lr_schedule", "step")
    if lr_schedule == "cosine":
        T_max = cfg.get("cosine_T_max", cfg.epochs)
        eta_min = cfg.get("cosine_eta_min", cfg.lr * 0.01)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=T_max, eta_min=eta_min)
    else:
        scheduler = optim.lr_scheduler.StepLR(
            optimizer, step_size=cfg.step_size, gamma=cfg.gamma)

    scaler = GradScaler() if cfg.use_amp else None
    return optimizer, scheduler, scaler


def _checkpoint_path(cfg, name):
    """Build checkpoint path consistent with save_model()."""
    dataset_name = os.path.basename(cfg.dataset.rstrip("/"))
    ow = "open_world" if cfg.ow else "close_world"
    return os.path.join(cfg.output_dir, f"checkpoint/{dataset_name}/{ow}/{name}")


def _save_memory_bank(memory_bank, cfg, rank, name, sync=True):
    """Save the training-time bank next to the model checkpoints.

    ``sync`` is a collective: every rank must call it, so it happens before
    the ``rank == 0`` write guard.  The state dict lives on CPU.
    """
    if memory_bank is None:
        return
    if sync:
        memory_bank.sync_stats()
    if rank != 0:
        return
    path = _checkpoint_path(cfg, name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(memory_bank.state_dict(), path)
    logger.info(f"Memory bank saved to {path}")


def save_model(
    E, rank, model,
    optimizer, scheduler,
    history,
    best_metric,
    name,
    cfg,
):
    if isinstance(model, FSDP):
        save_policy = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, save_policy):
            cpu_state = model.state_dict()
        # FSDP 下 optimizer.state_dict() 只含本 rank 持有的参数分片（以及少数
        # 未分片的小参数），直接保存会丢掉其余 rank 的 Adam 动量，checkpoint 里
        # 也就看不到 a_attn / o_attn 等分片参数的 optimizer state。必须用
        # FSDP.optim_state_dict() 聚合为以参数名为 key 的完整状态；这是集合操作，
        # 所有 rank 都要调用。
        opt_state = FSDP.optim_state_dict(model, optimizer)
    else:
        # DDP / 普通模式：每卡完整副本，state_dict 与 optimizer.state_dict()
        # 各自完整；仅 rank 0 保存。
        cpu_state = _model_state_dict(model)
        opt_state = optimizer.state_dict() if rank == 0 else None

    if rank == 0:
        checkpoint_path = _checkpoint_path(cfg, name)
        os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
        torch.save({
            "epoch": E,
            "model_state_dict": cpu_state,
            "optimizer_state_dict": opt_state,
            "scheduler_state_dict": scheduler.state_dict(),
            "loss": history,
            "best_metric": best_metric,
            "cfg": cfg,
        }, checkpoint_path)
        logger.info(f"Model saved to {checkpoint_path}")


def setup_stage1_optimizer(model, cfg):
    """Stage 1 optimizer: only trainable params, higher lr from stage1_lr."""
    params = [p for p in model.parameters() if p.requires_grad]
    lr = float(cfg.stage1_lr)
    optimizer = _make_adamw(params, lr, float(cfg.stage1_weight_decay))

    lr_schedule = cfg.get("lr_schedule", "step")
    if lr_schedule == "cosine":
        T_max = cfg.get("cosine_T_max", cfg.epochs)
        eta_min = cfg.get("cosine_eta_min", lr * 0.01)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=T_max, eta_min=eta_min)
    else:
        scheduler = optim.lr_scheduler.StepLR(
            optimizer, step_size=cfg.step_size, gamma=cfg.gamma)

    scaler = GradScaler() if cfg.use_amp else None
    return optimizer, scheduler, scaler


def _build_vocab(model, train_dataset, eval_dataset, cfg, rank, world_size):
    """Build and sync CLIP text vocab embeddings for a given model."""
    visual_backbone = model.backbone
    if hasattr(visual_backbone, "set_text_vocab"):
        visual_backbone.set_text_vocab(eval_dataset.vocab)
    t_a, t_o, t_c = build_and_sync_vocab_text_embeddings(
        visual_backbone, eval_dataset, cfg.dim, rank, world_size,
    )
    train_dataset.set_vocab_embeddings(t_a, t_o, t_c)
    eval_dataset.set_vocab_embeddings(t_a, t_o, t_c)


def _wrap_fsdp(model, rank, cfg=None):
    """FSDP-wrap a model with standard settings."""
    # CPU offload: reduces GPU memory at the cost of speed.
    # Enable via config: fsdp_cpu_offload: true
    cpu_offload = CPUOffload(
        offload_params=bool(cfg.get("fsdp_cpu_offload", False)) if cfg else False
    )
    return FSDP(
        model,
        device_id=rank,
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        use_orig_params=True,
        sync_module_states=True,
        backward_prefetch=BackwardPrefetch.BACKWARD_POST,
        limit_all_gathers=True,
        cpu_offload=cpu_offload,
    )


def _wrap_model(model, rank, world_size, cfg=None):
    """按配置选择分布式包装：DDP 或 FSDP。

    ``distributed: ddp | fsdp``（默认 ddp）：
      * DDP：每卡完整模型副本，梯度 all-reduce（只同步 requires_grad 参数）。
        本模型 572M 参数中仅 21.5M 可训练（CLIP 主干冻结），FSDP 会对冻结
        参数也做每层/每块 all-gather + reduce-scatter，多卡时通信开销远大于
        梯度 all-reduce；24GB 卡可容纳完整副本（~15GB 显存），故 DDP 更快。
      * FSDP：保留原 FULL_SHARD 行为（参数分片，适合更大模型/显存受限场景）。
    """
    backend = (cfg.get("distributed", "ddp") if cfg else "ddp")
    backend = str(backend).lower()
    if world_size <= 1 and dist.get_world_size() <= 1:
        # 单卡单进程：无需包装（保持与原逻辑一致，避免不必要的 DDP 通信初始化）
        return model
    if backend == "fsdp":
        return _wrap_fsdp(model, rank, cfg)
    # DDP：按设备上的模型构造（model 已在 rank 设备上）
    device_ids = [rank] if torch.cuda.is_available() else None
    return DDP(
        model,
        device_ids=device_ids,
        output_device=rank if torch.cuda.is_available() else None,
        broadcast_buffers=True,
        find_unused_parameters=bool(cfg.get("ddp_find_unused_parameters", True)) if cfg else True,
    )


def _model_state_dict(model):
    """取模型完整 state_dict（兼容 DDP / FSDP / 普通模式）。"""
    if isinstance(model, FSDP):
        save_policy = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, save_policy):
            return model.state_dict()
    # DDP / 普通模型：unwrap 后取（DDP.state_dict 的 key 带 module. 前缀）
    base = model.module if hasattr(model, "module") else model
    return {k: v.detach().cpu() for k, v in base.state_dict().items()}


def main(rank, world_size, cfg):
    setup(rank, world_size)

    logger.start_timer(rank, "load data")
    train_dataset, eval_dataset = make_dataset(
        cfg.get("dataset_name", "C_GQA"), cfg.dataset,
        cfg.train_split, cfg.eval_split, cfg.ow)

    if rank == 0:
        logger.info(
            f"train all set size: {len(eval_dataset.vocab['train_pair']['set'])}\n"
            f"test  all set size: {len(eval_dataset.vocab['test_pair'  ]['set'])}\n"
            f"val   all set size: {len(eval_dataset.vocab['val_pair'  ]['set'])}\n"
            f"all   all set size: {len(eval_dataset.vocab['all_pair' ]['set'])}\n"
            f"train data number: {len(eval_dataset.data_info['train'])}\n"
            f"test  data number: {len(eval_dataset.data_info['test' ])}\n"
            f"val   data number: {len(eval_dataset.data_info['val'  ])}\n"
        )
    local_batch_size = cfg.B // world_size
    local_workers = cfg.num_workers // world_size
    train_sampler = DistributedSampler(
        train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=local_batch_size,
        sampler=train_sampler,
        collate_fn=train_dataset.collate_fn,
        shuffle=False,
        pin_memory=True,
        drop_last=True,
        **worker_loader_kwargs(local_workers),
    )
    logger.stop_timer(rank, "load data", "Train Dataset initialized")
    logger.start_timer(rank, "load data")

    eval_sampler = DistributedSampler(eval_dataset, num_replicas=world_size, rank=rank, shuffle=False)
    eval_dataloader = DataLoader(
        eval_dataset,
        batch_size=cfg.B // world_size,
        sampler=eval_sampler,
        collate_fn=eval_dataset.collate_fn,
        shuffle=False,
        pin_memory=True,
        drop_last=False,
        **worker_loader_kwargs(local_workers),
    )
    logger.stop_timer(rank, "load data", "Eval Dataset initialized")

    # ------------------------------------------------------------------
    #  Stage 1 config
    # ------------------------------------------------------------------
    stage1_epochs = cfg.get("stage1_epochs", 0)
    stage1_ckpt_path = None

    # ==================================================================
    #  Stage 1: Object Evidence Warmup（仅训练 o_attn / o_head / o_query）
    # ==================================================================
    if stage1_epochs > 0 and cfg.model_name == "core":
        logger.start_timer(rank, "load model")
        model = CORE(cfg).to(rank)
        model.current_stage = "stage1"

        # CLIP2 already freezes all CLIP params internally.
        # Additionally freeze CORE-level params that should NOT train in Stage 1.
        trainable_prefixes = ("o_attn", "o_head", "o_query")
        for name, param in model.named_parameters():
            if param.requires_grad \
               and not any(name.startswith(p) for p in trainable_prefixes) \
               and "backbone.lrpm" not in name:
                param.requires_grad = False
        if rank == 0:
            n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            n_total = sum(p.numel() for p in model.parameters())
            logger.info(
                f"Stage 1: frozen {n_total - n_trainable:,}/{n_total:,} params "
                f"({100*(n_total-n_trainable)/n_total:.1f}%), "
                f"trainable: {n_trainable:,}"
            )

        # Vocab embeddings (prompt-based, pre-computed once into static buffer)
        logger.start_timer(rank, "vocab embedding")
        _build_vocab(model, train_dataset, eval_dataset, cfg, rank, world_size)
        logger.stop_timer(rank, "vocab embedding", "Stage 1 vocab embeddings built")

        # ★ OOM 修复：CLIP frozen 时无需每 batch 重编码 5K+ 文本。
        #    静态 buffer 已包含 prompt 文本特征，关闭 per-batch 重编码可节省 ~10GiB 显存。
        model.backbone.text_finetune_method = "none"

        # 分布式包装（DDP / FSDP，按 cfg.distributed 选择）
        fsdp_model = _wrap_model(model, rank, world_size, cfg)
        logger.stop_timer(rank, "load model", "Stage 1 model initialized")

        # Criterion (stage1: object classification only)
        criterion = CORECriterion(cfg).to(rank)
        criterion.current_stage = "stage1"
        criterion.set_vocab_embeddings(train_dataset.vocab_embed["train"])

        # Stage 1 optimizer (higher lr)
        s1_optimizer, s1_scheduler, s1_scaler = setup_stage1_optimizer(fsdp_model, cfg)

        # Evaluator
        evaluator = SetEvaluator(eval_dataset, cfg).to(rank)
        evaluator.set_vocab_embeddings(eval_dataset.vocab_embed["all"])

        # --- Stage 1 training loop ---
        if rank == 0:
            logger.info(
                f"Stage 1: Object Evidence Warmup\n"
                f"Epochs:    {stage1_epochs}\n"
                f"Trainable: o_attn, o_head, o_query, LRPM\n"
                f"Losses:    loss_obj, loss_aux_obj\n"
                f"LR:        {cfg.stage1_lr}\n"
                f"WD:        {cfg.stage1_weight_decay}\n"
                f"Data:      {len(eval_dataset.data_info['train'])} train samples, "
                f"{len(train_dataloader)} batches/epoch\n"
                f"GPU B:     {cfg.B // world_size}/GPU × {world_size} GPUs\n"
            )
        stage1_history = defaultdict(list)
        best_s1_metric = {}
        for E in range(stage1_epochs):
            train_sampler.set_epoch(E)
            avg_loss = train_one_epoch(
                model=fsdp_model,
                criterion=criterion,
                optimizer=s1_optimizer,
                data_loader=train_dataloader,
                E=E,
                rank=rank,
                cfg=cfg,
                scaler=s1_scaler,
            )
            s1_scheduler.step()

            if rank == 0:
                for k, v in avg_loss.items():
                    stage1_history[k].append(v)

            # Eval every eval_freq epochs, or on the last epoch
            if (E + 1) % cfg.eval_freq == 0 or (E + 1) == stage1_epochs:
                if rank == 0:
                    logger.info("Stage 1 evaluating...")
                stats = stage1_evaluate(
                    model=fsdp_model,
                    evaluator=evaluator,
                    data_loader=eval_dataloader,
                    rank=rank,
                    cfg=cfg,
                    epoch_label=f"s1_{E + 1}",
                    train_loader=train_dataloader,
                )

                if rank == 0 and stats is not None:
                    logger.info(
                        f"--- Stage 1 Eval Epoch: [{E + 1}/{stage1_epochs}] ---\n"
                        f"    Obj Head Acc: {stats['o_head_acc']:.4f}\n"
                        f"    loss_obj:     {avg_loss.get('loss_obj', 0):.4f}\n"
                        f"    loss_aux_obj: {avg_loss.get('loss_aux_obj', 0):.4f}\n"
                        f"    total_loss:   {avg_loss.get('total_loss', 0):.4f}"
                    )

                # Save best Stage 1 checkpoint by o_head_acc.
                # FSDP state_dict / optim_state_dict are collective, so the
                # rank-0 improvement decision is broadcast and all ranks call
                # save_model together.
                improve_s1 = torch.zeros(1, device=rank)
                if rank == 0 and stats is not None:
                    o_head = stats.get('o_head_acc', 0)
                    if not best_s1_metric or o_head > best_s1_metric.get('o_head_acc', -1):
                        best_s1_metric = copy.deepcopy(stats)
                        best_s1_metric['stage1_epoch'] = E
                        improve_s1[0] = 1.0
                dist.broadcast(improve_s1, src=0)
                if improve_s1.item() > 0:
                    save_model(E, rank, fsdp_model, s1_optimizer, s1_scheduler,
                               stage1_history, best_s1_metric, "stage1_best.pth", cfg)

        stage1_ckpt_path = _checkpoint_path(cfg, "stage1_best.pth")
        if rank == 0:
            best_o_head = best_s1_metric.get('o_head_acc', float('nan'))
            logger.info(
                f"Stage 1 completed.\n"
                f"    Best o_head_acc: {best_o_head:.4f}  "
                f"(epoch {best_s1_metric.get('stage1_epoch', -1) + 1})\n"
                f"    Checkpoint:      {stage1_ckpt_path}"
            )

        # Clean up Stage 1
        del fsdp_model, model, criterion, s1_optimizer, s1_scheduler, evaluator
        torch.cuda.empty_cache()
        dist.barrier()
        if rank == 0:
            logger.info("Stage 1 resources cleaned up")

    # ==================================================================
    #  Stage 2: Full CZSL training
    # ==================================================================
    logger.start_timer(rank, "load model")
    if cfg.model_name == "core":   model = CORE(cfg).to(rank)
    elif cfg.model_name == "cspq": model = CSPQ(cfg).to(rank)
    else: raise ValueError(f"Unknown model_name={cfg.model_name!r}")

    # Load Stage 1 pretrained weights (o_attn, o_head, o_query)
    if stage1_epochs > 0 and stage1_ckpt_path and os.path.exists(stage1_ckpt_path):
        n_keys, n_params = model.load_stage1_pretrained(stage1_ckpt_path)
        if rank == 0:
            logger.info(
                f"Stage 2: loaded {n_keys} keys ({n_params:,} params) "
                f"from {stage1_ckpt_path}"
            )

    # CLIP2 already freezes all CLIP backbone params internally.
    # CORE-level params start trainable by default — correct for Stage 2.
    if rank == 0:
        n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        n_total = sum(p.numel() for p in model.parameters())
        logger.info(
            f"Stage 2: {n_trainable:,}/{n_total:,} params trainable "
            f"({100*n_trainable/n_total:.1f}%)"
        )

    logger.start_timer(rank, "vocab embedding")
    _build_vocab(model, train_dataset, eval_dataset, cfg, rank, world_size)
    logger.stop_timer(rank, "vocab embedding", "Stage 2 vocab embeddings built")

    fsdp_model = _wrap_model(model, rank, world_size, cfg)
    logger.stop_timer(rank, "load model", "Stage 2 model initialized")

    if cfg.model_name == "core":
        criterion = CORECriterion(cfg).to(rank)
        criterion.current_stage = "stage2"
    else:  # cspq
        criterion = CSPQCriterion(cfg).to(rank)
        criterion.set_attr_type_ids(build_attr_type_ids(
            eval_dataset.vocab["attr"]["id2str"],
            tuple(cfg.attr_type_names),
            cfg.attr_type_map,
        ))
    criterion.set_vocab_embeddings(train_dataset.vocab_embed["train"])

    # Logit-Adjusted CE: compute per-class training frequencies
    logit_adj_tau = cfg.get("logit_adj_tau", 0.0)
    if logit_adj_tau > 0 and cfg.model_name == "core":
        import numpy as np
        train_labels = train_dataset.label
        # Object frequencies
        obj_labels = train_labels.get("obj_label")
        obj_counts = np.bincount(obj_labels, minlength=len(train_dataset.vocab["obj"]["id2str"]))
        freq_o = torch.from_numpy(obj_counts.astype(np.float32))
        freq_o = freq_o / freq_o.sum()
        # Attribute frequencies
        attr_labels = train_labels.get("attr_label")
        attr_counts = np.bincount(attr_labels, minlength=len(train_dataset.vocab["attr"]["id2str"]))
        freq_a = torch.from_numpy(attr_counts.astype(np.float32))
        freq_a = freq_a / freq_a.sum()
        # Composition frequencies
        pair_labels = train_labels.get("pair_label")
        # pair_label 是 train_pair 行序（与训练期 t_c = train_id_pair 对齐），
        # minlength 必须用 train_pair 而非 all_pair，否则 freq_c (7767) 与
        # logits_c (5592) 维度不匹配。
        pair_counts = np.bincount(pair_labels, minlength=len(train_dataset.vocab["train_pair"]["id2str"]))
        freq_c = torch.from_numpy(pair_counts.astype(np.float32))
        freq_c = freq_c / freq_c.sum()
        criterion.set_logit_adjustment(freq_a, freq_o, freq_c, tau=logit_adj_tau)
        logger.info(f"Logit-adjusted CE enabled: tau={logit_adj_tau}")

    optimizer, scheduler, scaler = setup_optimizer(fsdp_model, cfg)

    evaluator = SetEvaluator(eval_dataset, cfg).to(rank)
    evaluator.set_vocab_embeddings(eval_dataset.vocab_embed["all"])

    # ---- Training-time memory bank -------------------------------------
    # 用 GT 标签在训练集上在线累积（不再是 eval 期的伪标签），每步把
    # unit-scale 偏置加回 pair logits 做协同训练；eval 复用这份统计量。
    memory_bank = None
    train_id_pair = None
    if (cfg.get("memory_bank_train", False)
            and cfg.get("use_memory_bank", False)
            and cfg.model_name == "core"):
        from model.memory_bank import PatchMemoryBank, feature_mode_from_cfg

        memory_bank = PatchMemoryBank(
            dim=cfg.dim,
            n_layers=len(cfg.layer_indices),
            n_attrs=len(train_dataset.vocab["attr"]["id2str"]),
            n_objs=len(train_dataset.vocab["obj"]["id2str"]),
            epsilon=cfg.get("memory_bank_epsilon", 0.1),
            topk=cfg.get("memory_bank_topk", 10),
            layer_indices=list(cfg.layer_indices),
            refresh_every=cfg.get("memory_bank_train_refresh_every", 20),
            l2norm=cfg.get("memory_bank_l2norm", True),
            row_zscore=cfg.get("memory_bank_row_zscore", True),
            cov_mode=cfg.get("memory_bank_cov", "branch"),
            feature_mode=feature_mode_from_cfg(cfg),
        )
        train_id_pair = train_dataset.vocab["train_id_pair"]
        if rank == 0:
            logger.info(
                f"Memory bank (training): GT-labelled online accumulation, "
                f"gate_scale={cfg.get('memory_bank_gate_scale', 0.1)}, "
                f"warmup_batches={cfg.get('memory_bank_train_warmup', 200)}, "
                f"refresh={cfg.get('memory_bank_train_refresh_every', 20)}, "
                f"sync={cfg.get('memory_bank_train_sync_every', 50)}, "
                f"classes: {len(train_dataset.vocab['attr']['id2str'])} attr / "
                f"{len(train_dataset.vocab['obj']['id2str'])} obj, "
                f"pairs: {len(train_id_pair)}"
            )

    start_epoch = 0
    history = defaultdict(list)
    best_metric = {}
    if cfg.resume:
        if rank == 0: logger.info(f"Loading checkpoint from {cfg.resume}")
        checkpoint = torch.load(cfg.resume, map_location="cpu", weights_only=False)

        # model (tolerant: 旧 checkpoint 可能带有已删除的死参数)
        if isinstance(fsdp_model, FSDP):
            with FSDP.state_dict_type(fsdp_model, StateDictType.FULL_STATE_DICT):
                _, n_skipped = load_matching_state_dict(
                    fsdp_model, checkpoint["model_state_dict"])
        else:
            # DDP：加载到 unwrap 后的底层模型（key 不含 module. 前缀）
            base_model = fsdp_model.module if hasattr(fsdp_model, "module") else fsdp_model
            _, n_skipped = load_matching_state_dict(
                base_model, checkpoint["model_state_dict"])
        if rank == 0 and n_skipped:
            logger.info(
                f"Resume: skipped {n_skipped} retired parameter(s) "
                f"not present in the current model"
            )

        # optimizer
        opt_state = checkpoint.get("optimizer_state_dict")
        if isinstance(fsdp_model, FSDP):
            if opt_state and opt_state.get("state") and all(
                    isinstance(k, str) for k in opt_state["state"].keys()):
                opt_state_dict = FSDP.optim_state_dict_to_load(
                    model=fsdp_model,
                    optim=optimizer,
                    optim_state_dict=opt_state,
                )
                optimizer.load_state_dict(opt_state_dict)
            elif opt_state:
                # 旧 checkpoint：FSDP 下直接存了 optimizer.state_dict()，只有
                # rank0 未分片参数的 int-id 局部状态，无法还原各 rank 动量。
                # 跳过 optimizer 状态（Adam 重新起步），避免加载崩溃。
                if rank == 0:
                    logger.info(
                        "Resume: legacy rank-local optimizer state detected "
                        "(not FSDP-aggregated); skipping optimizer state load"
                    )
        elif opt_state and opt_state.get("state"):
            # DDP / 普通模式：optimizer.state_dict 为完整状态（int 参数 id）；
            # 旧 checkpoint 的字符串 key（FSDP 聚合格式）无法直接加载，跳过。
            if all(isinstance(k, int) for k in opt_state["state"].keys()):
                optimizer.load_state_dict(opt_state)
            elif rank == 0:
                logger.info(
                    "Resume: FSDP-aggregated optimizer state on non-FSDP model; "
                    "skipping optimizer state load"
                )
        elif opt_state:
            # 旧 checkpoint：FSDP 下直接存了 optimizer.state_dict()，只有
            # rank0 未分片参数的 int-id 局部状态，无法还原各 rank 动量。
            # 跳过 optimizer 状态（Adam 重新起步），避免加载崩溃。
            if rank == 0:
                logger.info(
                    "Resume: legacy rank-local optimizer state detected "
                    "(not FSDP-aggregated); skipping optimizer state load"
                )

        # scheduler
        if "scheduler_state_dict" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        start_epoch = checkpoint["epoch"] + 1
        history = defaultdict(list, checkpoint["loss"])
        best_metric = checkpoint["best_metric"]

    if rank == 0:
        stage_label = " (Stage 2)" if stage1_epochs > 0 else ""
        logger.info(f"Start training on {world_size} GPUs with {type(fsdp_model).__name__}...{stage_label}")

    for E in range(start_epoch, cfg.epochs):
        train_sampler.set_epoch(E)
        eval_sampler.set_epoch(E)

        avg_loss = train_one_epoch(
            model=fsdp_model,
            criterion=criterion,
            optimizer=optimizer,
            data_loader=train_dataloader,
            E=E,
            rank=rank,
            cfg=cfg,
            scaler=scaler,
            memory_bank=memory_bank,
            train_id_pair=train_id_pair,
        )
        scheduler.step()
        if rank == 0:
            for k, v in avg_loss.items():
                history[k].append(v)

        if (E + 1) % cfg.eval_freq == 0 or (E + 1) == cfg.epochs:
            if rank == 0:
                logger.info(f"Evaluating...")
            if memory_bank is not None:
                # 让各卡在评估前持有同一份统计量
                memory_bank.sync_stats()
            stats = evaluate(
                model=fsdp_model,
                evaluator=evaluator,
                data_loader = eval_dataloader,
                rank=rank,
                cfg=cfg,
                epoch_label=str(E + 1),
                all_id_pair=eval_dataset.vocab["all_id_pair"],
                external_bank=memory_bank,
            )
            # 与 checkpoint_epoch_{E}.pth 同名的 bank 快照，外加最新的
            # memory_bank.pth（test.py 自动加载的默认路径）。
            _save_memory_bank(
                memory_bank, cfg, rank, f"memory_bank_epoch_{E}.pth", sync=False)
            _save_memory_bank(
                memory_bank, cfg, rank, "memory_bank.pth", sync=False)

            # 保存最佳模型。
            # FSDP 的 FULL_STATE_DICT state_dict() 是集合操作，必须所有 rank 参与；
            # rank0 用固定指标顺序算出改进位，再广播成张量给所有 rank 统一调用。
            improved_flag = torch.zeros(len(EVAL_METRIC_KEYS))
            if rank == 0:
                if not best_metric:
                    best_metric = copy.deepcopy(stats)
                else:
                    for i, k in enumerate(EVAL_METRIC_KEYS):
                        v = stats[k]
                        # 旧 checkpoint 的 best_metric 可能缺少新增键；nan 比较为 False
                        if v > best_metric.get(k, float("-inf")):
                            best_metric[k] = v
                            improved_flag[i] = 1.0
            improved_flag = improved_flag.to(rank)
            dist.broadcast(improved_flag, src=0)
            for k, flag in zip(EVAL_METRIC_KEYS, improved_flag.tolist()):
                if flag <= 0:
                    continue
                save_model(
                    E, rank, fsdp_model,
                    optimizer, scheduler,
                    history,
                    best_metric,
                    f"checkpoint_best_{k}.pth",
                    cfg,
                )
        if (E + 1) % cfg.save_freq == 0 or (E + 1) == cfg.epochs:
            save_model(
                E, rank, fsdp_model,
                optimizer, scheduler,
                history,
                best_metric,
                f"checkpoint_epoch_{E}.pth",
                cfg,
            )

    if memory_bank is not None:
        _save_memory_bank(memory_bank, cfg, rank, "memory_bank.pth")
        if rank == 0:
            logger.info(memory_bank.summary())

    if len(history) > 0 and rank == 0:
        plot_loss_history(history, cfg.output_dir)

    # 先由所有 rank 同步并释放分布式/模型资源，再销毁进程组，避免某 rank
    # 提前退出导致其它 rank 的 CUDA/NCCL 在退出阶段报 driver shutting down。
    dist.barrier()
    del fsdp_model
    if memory_bank is not None:
        del memory_bank
    torch.cuda.empty_cache()
    dist.barrier()
    dist.destroy_process_group()

    # 训练结束：从统一日志中提取最佳指标并追加到 summary.log
    if rank == 0:
        run_paths = get_run_paths()
        append_run_summary(
            run_dir=run_paths.root,
            log_file=run_paths.run_log,
            label=os.environ.get("QUADDEC_RUN_LABEL") or cfg.get("_config_path"),
            status="success",
            exit_code=0,
            run_id=get_run_id(),
        )


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='./config/default.yaml')
    args = parser.parse_args()

    path = args.config
    cfg = load_yaml(path)
    cfg["_config_path"] = path

    if cfg.clip_arch == "ViT-B/32": cfg.dim = 512
    else:                           cfg.dim = 768

    model_cfg = cfg[cfg.model_name]
    for key, value in model_cfg.items():
        cfg[key] = value

    # 所有产物统一写进 run 目录，不再散落到 ./output
    run_paths = prepare_run_dir()
    cfg.output_dir = str(run_paths.output_dir)
    if cfg.get("resume"):
        cfg.resume = resolve_output_path(cfg.resume, run_paths)
    os.environ["CUDA_VISIBLE_DEVICES"] = cfg.gpus

    # 固定 run id 并传给 spawn 出来的子进程，保证训练结束时写总结的幂等键一致
    run_id = get_run_id()
    os.environ.setdefault("QUADDEC_RUN_ID", run_id)

    logger.info(
        f"Run directory: {run_paths.root}\n"
        f"  run id:   {run_id}\n"
        f"  run log:  {run_paths.run_log}\n"
        f"  output:   {run_paths.output_dir}"
    )

    # Blackwell (RTX 5090) + P2P kernel patch 导致 NCCL broadcast
    # 在接收方 GPU 上永远无法完成的 bug。禁用 NCCL P2P 强制走 host
    # memory 中转，避免训练过程中 CUDA sync 死锁。
    # 参考: https://github.com/aikitoria/open-gpu-kernel-modules
    # os.environ.setdefault("NCCL_P2P_DISABLE", "1")

    WORLD_SIZE = torch.cuda.device_count()
    mp.spawn(
        main,
        args=(WORLD_SIZE, cfg),
        nprocs=WORLD_SIZE,
        join=True,
    )
