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
if torch.__version__ >= "2.4.0": from torch.amp import GradScaler
else:                            from torch.cuda.amp import GradScaler

from model import QuadDec, CORE, ARTQ, CSPQ, CEF
from utils import load_yaml, get_logger, plot_loss_history
from utils.engine import train_one_epoch, evaluate, stage1_evaluate

from utils.criterions.criterion import SetCriterion
from utils.criterions.artq_criterion import ARTQCriterion
from utils.criterions.core_criterion import CORECriterion
from utils.criterions.cspq_criterion import CSPQCriterion

from utils.attr_types import build_attr_type_ids
from utils.evaluator import SetEvaluator
from utils.vocab_clip import build_and_sync_vocab_text_embeddings
from dataset import CompositionCycleBatchSampler, make_dataset

logger = get_logger(__name__, "./log", "main.log")


def setup(rank, world_size):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "12355"

    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)


def setup_optimizer(model, cfg):
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.AdamW(params, lr=float(cfg.lr), weight_decay=float(cfg.weight_decay))
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=cfg.step_size, gamma=cfg.gamma)
    
    if cfg.use_amp: scaler = GradScaler()
    else:           scaler = None
    return optimizer, scheduler


def _checkpoint_path(cfg, name):
    """Build checkpoint path consistent with save_model()."""
    dataset_name = cfg.dataset.split("/")[-1]
    ow = "open_world" if cfg.ow else "close_world"
    return os.path.join(cfg.output_dir, f"checkpoint/{dataset_name}/{ow}/{name}")


def save_model(
    E, rank, model,
    optimizer, scheduler,
    history,
    best_metric,
    name,
    cfg,
):
    save_policy = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
    with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, save_policy):
        cpu_state = model.state_dict()

    if rank == 0:
        checkpoint_path = _checkpoint_path(cfg, name)
        os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
        torch.save({
            "epoch": E,
            "model_state_dict": cpu_state,
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "loss": history,
            "best_metric": best_metric,
            "cfg": cfg,
        }, checkpoint_path)
        logger.info(f"Model saved to {checkpoint_path}")


def setup_stage1_optimizer(model, cfg):
    """Stage 1 optimizer: only trainable params, higher lr from stage1_lr."""
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.AdamW(params, lr=float(cfg.stage1_lr), weight_decay=float(cfg.stage1_weight_decay))
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=cfg.step_size, gamma=cfg.gamma)
    scaler = GradScaler() if cfg.use_amp else None
    return optimizer, scheduler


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


def _wrap_fsdp(model, rank):
    """FSDP-wrap a model with standard settings."""
    return FSDP(
        model,
        device_id=rank,
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        use_orig_params=True,
        sync_module_states=True,
        backward_prefetch=BackwardPrefetch.BACKWARD_POST,
        limit_all_gathers=True,
        cpu_offload=CPUOffload(offload_params=False),
    )


def main(rank, world_size, cfg):
    setup(rank, world_size)

    logger.start_timer(rank, "load data")
    train_dataset, eval_dataset = make_dataset("C_GQA", cfg.dataset, cfg.train_split, cfg.eval_split, cfg.ow)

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
    if cfg.get("use_cycle_sampler", False) and cfg.model_name == "cef":
        train_sampler = CompositionCycleBatchSampler(
            train_dataset,
            batch_size=local_batch_size,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            seed=cfg.get("cycle_sampler_seed", 0),
            drop_last=True,
            num_cycles=cfg.get("cycle_sampler_num_cycles", 1),
        )
        train_dataloader = DataLoader(
            train_dataset,
            batch_sampler=train_sampler,
            num_workers=cfg.num_workers // world_size,
            collate_fn=train_dataset.collate_fn,
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=4,
            multiprocessing_context="spawn" if cfg.num_workers > 0 else None,
        )
    else:
        train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
        train_dataloader = DataLoader(
            train_dataset,
            batch_size=local_batch_size,
            sampler=train_sampler,
            num_workers=cfg.num_workers // world_size,
            collate_fn=train_dataset.collate_fn,
            shuffle=False,
            pin_memory=True,
            drop_last=True,
            persistent_workers=True,
            prefetch_factor=4,
            multiprocessing_context="spawn" if cfg.num_workers > 0 else None,
        )
    logger.stop_timer(rank, "load data", "Train Dataset initialized")
    logger.start_timer(rank, "load data")

    eval_sampler = DistributedSampler(eval_dataset, num_replicas=world_size, rank=rank, shuffle=False)
    eval_dataloader = DataLoader(
        eval_dataset,
        batch_size=cfg.B // world_size,
        sampler=eval_sampler,
        num_workers=cfg.num_workers // world_size,
        collate_fn=eval_dataset.collate_fn,
        shuffle=False,
        pin_memory=True,
        drop_last=False,
        persistent_workers=True,
        prefetch_factor=4,
        multiprocessing_context="spawn" if cfg.num_workers > 0 else None,
    )
    logger.stop_timer(rank, "load data", "Eval Dataset initialized")

    # ------------------------------------------------------------------
    #  Two-stage setup: GQA bbox lookup
    # ------------------------------------------------------------------
    stage1_epochs = cfg.get("stage1_epochs", 0)
    stage1_ckpt_path = None

    if stage1_epochs > 0 and cfg.model_name == "core":
        from utils.gqa_bbox import GQABboxLookup
        gqa_dir = cfg.get("gqa_scene_graph_dir", "/home/data/GQA")
        vg_dir = cfg.get("vg_data_dir", "/home/spfa/data/VG")
        bbox_lookup = GQABboxLookup(gqa_scene_graph_dir=gqa_dir, vg_data_dir=vg_dir)
        train_dataset.gqa_bbox_lookup = bbox_lookup
        eval_dataset.gqa_bbox_lookup = bbox_lookup  # for visualization in stage1_evaluate
        n_layers = len(cfg.layer_indices)
        train_dataset.gqa_n_layers = n_layers
        eval_dataset.gqa_n_layers = n_layers
        if rank == 0:
            logger.info(f"GQA bbox lookup initialized at {gqa_dir}")

    # ==================================================================
    #  Stage 1: Bbox 定位训练
    # ==================================================================
    if stage1_epochs > 0 and cfg.model_name == "core":
        logger.start_timer(rank, "load model")
        # Create Stage 1 model with sparse_patch_ratio=1.0 (DFL needs all scores)
        s1_cfg = copy.deepcopy(cfg)
        s1_cfg["sparse_patch_ratio"] = 1.0
        model = CORE(s1_cfg).to(rank)

        # CLIP2 already freezes all CLIP params internally.
        # Additionally freeze CORE-level params that should NOT train in Stage 1.
        trainable_prefixes = ("selector", "o_attn", "o_head", "o_query")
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

        # FSDP
        fsdp_model = _wrap_fsdp(model, rank)
        logger.stop_timer(rank, "load model", "Stage 1 model initialized")

        # Criterion (stage1: only obj classification + bbox regression)
        criterion = CORECriterion(cfg).to(rank)
        criterion.current_stage = "stage1"
        criterion.set_vocab_embeddings(train_dataset.vocab_embed["train"])

        # Stage 1 optimizer (higher lr)
        s1_optimizer, s1_scheduler = setup_stage1_optimizer(fsdp_model, cfg)

        # Evaluator
        evaluator = SetEvaluator(eval_dataset, cfg).to(rank)
        evaluator.set_vocab_embeddings(eval_dataset.vocab_embed["all"])

        # --- Stage 1 training loop ---
        if rank == 0:
            logger.info(
                f"Stage 1: Bbox Localization Training\n"
                f"Epochs:    {stage1_epochs}\n"
                f"Trainable: selector, o_attn, o_head, o_query, LRPM\n"
                f"Losses:    loss_obj + λ·loss_bbox (λ={cfg.lambda_bbox})\n"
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
                        f"    loss_bbox:    {avg_loss.get('loss_bbox', 0):.4f}\n"
                        f"    total_loss:   {avg_loss.get('total_loss', 0):.4f}"
                    )

                    # Save best Stage 1 checkpoint by o_head_acc (primary Stage 1 metric)
                    o_head = stats.get('o_head_acc', 0)
                    if not best_s1_metric or o_head > best_s1_metric.get('o_head_acc', -1):
                        best_s1_metric = copy.deepcopy(stats)
                        best_s1_metric['stage1_epoch'] = E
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

    # Clear GQA bbox lookup (no longer needed in Stage 2)
    train_dataset.gqa_bbox_lookup = None

    # ==================================================================
    #  Stage 2: Full CZSL training
    # ==================================================================
    logger.start_timer(rank, "load model")
    if cfg.model_name == "artq":   model = ARTQ(cfg).to(rank)
    elif cfg.model_name == "core": model = CORE(cfg).to(rank)
    elif cfg.model_name == "cspq": model = CSPQ(cfg).to(rank)
    elif cfg.model_name == "cef":  model = CEF(cfg).to(rank)
    else:                          model = QuadDec(cfg).to(rank)

    # Load Stage 1 pretrained weights (selector, o_attn, o_head, o_query)
    if stage1_epochs > 0 and stage1_ckpt_path:
        if cfg.model_name == "core":
            n_keys, n_params = model.load_stage1_pretrained(stage1_ckpt_path)
            if rank == 0:
                logger.info(
                    f"Stage 2: loaded {n_keys} keys ({n_params:,} params) "
                    f"from {stage1_ckpt_path}"
                )
        else:
            if rank == 0:
                logger.warning(
                    f"Stage 1 checkpoint exists but model is {cfg.model_name!r}, "
                    f"not CORE — skipping load."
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

    fsdp_model = _wrap_fsdp(model, rank)
    logger.stop_timer(rank, "load model", "Stage 2 model initialized")

    if cfg.model_name == "artq":
        criterion = ARTQCriterion(cfg).to(rank)
        criterion.set_attr_type_ids(build_attr_type_ids(
            eval_dataset.vocab["attr"]["id2str"],
            tuple(cfg.attr_type_names),
            cfg.attr_type_map,
        ))
    elif cfg.model_name == "core":
        criterion = CORECriterion(cfg).to(rank)
        criterion.current_stage = "stage2"
    elif cfg.model_name == "cspq":
        criterion = CSPQCriterion(cfg).to(rank)
        criterion.set_attr_type_ids(build_attr_type_ids(
            eval_dataset.vocab["attr"]["id2str"],
            tuple(cfg.attr_type_names),
            cfg.attr_type_map
        ))
    else:
        criterion = SetCriterion(cfg).to(rank)
    criterion.set_vocab_embeddings(train_dataset.vocab_embed["train"])

    optimizer, scheduler = setup_optimizer(fsdp_model, cfg)

    evaluator = SetEvaluator(eval_dataset, cfg).to(rank)
    evaluator.set_vocab_embeddings(eval_dataset.vocab_embed["all"])

    start_epoch = 0
    history = defaultdict(list)
    best_metric = {}
    if cfg.resume:
        if rank == 0: logger.info(f"Loading checkpoint from {cfg.resume}")
        checkpoint = torch.load(cfg.resume, map_location="cpu", weights_only=False)

        # model
        with FSDP.state_dict_type(fsdp_model, StateDictType.FULL_STATE_DICT):
            fsdp_model.load_state_dict(checkpoint["model_state_dict"])

        # optimizer
        opt_state_dict = FSDP.optim_state_dict_to_load(
            model=fsdp_model,
            optim=optimizer,
            optim_state_dict=checkpoint["optimizer_state_dict"],
        )
        optimizer.load_state_dict(opt_state_dict)

        # scheduler
        if "scheduler_state_dict" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        start_epoch = checkpoint["epoch"] + 1
        history = checkpoint["loss"]
        best_metric = checkpoint["best_metric"]

    if rank == 0:
        stage_label = " (Stage 2)" if stage1_epochs > 0 else ""
        logger.info(f"Start training on {world_size} GPUs with FSDP...{stage_label}")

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
        )
        scheduler.step()
        if rank == 0:
            for k, v in avg_loss.items():
                history[k].append(v)

        if (E + 1) % cfg.eval_freq == 0 or (E + 1) == cfg.epochs:
            if rank == 0:
                logger.info(f"Evaluating...")
            stats = evaluate(
                model=fsdp_model,
                evaluator=evaluator,
                data_loader = eval_dataloader,
                rank=rank,
                cfg=cfg,
                epoch_label=str(E + 1),
            )

            # 保存最佳模型
            if not best_metric:
                best_metric = copy.deepcopy(stats)
            else:
                for k, v in best_metric.items():
                    if stats[k] <= v: continue
                    best_metric[k] = stats[k]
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

    if len(history) > 0 and rank == 0:
        plot_loss_history(history, cfg.output_dir)

    dist.destroy_process_group()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='./config/default.yaml')
    parser.add_argument('--vis', action='store_true', help='Generate paper visualizations after training')
    args = parser.parse_args()

    path = args.config
    cfg = load_yaml(path)
    cfg.vis = args.vis

    if cfg.clip_arch == "ViT-B/32": cfg.dim = 512
    else:                           cfg.dim = 768

    model_cfg = cfg[cfg.model_name]
    for key, value in model_cfg.items():
        cfg[key] = value

    os.makedirs(cfg.output_dir, exist_ok=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = cfg.gpus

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
