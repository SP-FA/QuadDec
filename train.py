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
from utils.engine import train_one_epoch, evaluate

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
        ow = "open_world" if cfg.ow else "close_world"
        dataset_name = cfg.dataset.split("/")[-1]
        checkpoint_path = os.path.join(cfg.output_dir, f"checkpoint/{dataset_name}/{ow}/{name}")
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
    )
    logger.stop_timer(rank, "load data", "Eval Dataset initialized")
    logger.start_timer(rank, "load model")
    if cfg.model_name == "artq": model = ARTQ(cfg).to(rank)
    elif cfg.model_name == "core": model = CORE(cfg).to(rank)
    elif cfg.model_name == "cspq": model = CSPQ(cfg).to(rank)
    elif cfg.model_name == "cef": model = CEF(cfg).to(rank)
    else: model = QuadDec(cfg).to(rank)

    # --- Scheme 3: two-stage GQA bbox training setup ---
    if cfg.model_name == "core" and cfg.get("two_stage_mode", "none") != "none":
        two_stage = cfg.get("two_stage_mode")
        if two_stage == "stage1":
            # Freeze everything except selector, o_attn, o_head, o_query, backbone.lrpm
            trainable_prefixes = ("selector", "o_attn", "o_head", "o_query")
            for name, param in model.named_parameters():
                if not any(name.startswith(p) for p in trainable_prefixes) \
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
            # Set up GQA bbox lookup on the train dataset
            from utils.gqa_bbox import GQABboxLookup
            gqa_dir = cfg.get("gqa_scene_graph_dir", "/home/data/GQA/sceneGraphs")
            bbox_lookup = GQABboxLookup(gqa_dir)
            train_dataset.gqa_bbox_lookup = bbox_lookup
            if rank == 0:
                logger.info(f"Stage 1: GQA bbox lookup initialized at {gqa_dir}")
        elif two_stage == "stage2":
            # Load Stage 1 checkpoint for selector + o_attn + o_head + o_query
            ckpt_path = cfg.get("stage1_checkpoint", "")
            if ckpt_path and os.path.exists(ckpt_path):
                n_keys, n_params = model.load_stage1_pretrained(ckpt_path)
                if rank == 0:
                    logger.info(
                        f"Stage 2: loaded {n_keys} keys ({n_params:,} params) "
                        f"from {ckpt_path}"
                    )
            elif rank == 0:
                logger.warning(f"Stage 2: checkpoint not found at {ckpt_path}")

    logger.start_timer(rank, "vocab embedding")
    visual_backbone = model.image.backbone if hasattr(model, "image") else model.backbone
    if hasattr(visual_backbone, "set_text_vocab"):
        visual_backbone.set_text_vocab(eval_dataset.vocab)
    t_a, t_o, t_c = build_and_sync_vocab_text_embeddings(
        visual_backbone,
        eval_dataset,
        cfg.dim,
        rank,
        world_size,
    )
    train_dataset.set_vocab_embeddings(t_a, t_o, t_c)
    eval_dataset.set_vocab_embeddings(t_a, t_o, t_c)
    logger.stop_timer(rank, "vocab embedding", "Vocabulary CLIP text embeddings built")

    fsdp_model = FSDP(
        model,
        device_id=rank,
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        use_orig_params=True,
        sync_module_states=True,
        backward_prefetch=BackwardPrefetch.BACKWARD_POST,
        limit_all_gathers=True,
        cpu_offload=CPUOffload(offload_params=False)
    )
    logger.stop_timer(rank, "load model", "Model architecture initialized")

    if cfg.model_name == "artq":
        criterion = ARTQCriterion(cfg).to(rank)
        criterion.set_attr_type_ids(build_attr_type_ids(
            eval_dataset.vocab["attr"]["id2str"],
            tuple(cfg.attr_type_names),
            cfg.attr_type_map,
        ))
    elif cfg.model_name == "core":
        criterion = CORECriterion(cfg).to(rank)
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

    if rank == 0: logger.info(f"Start training on {world_size} GPUs with FSDP...")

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
    os.environ.setdefault("NCCL_P2P_DISABLE", "1")

    WORLD_SIZE = torch.cuda.device_count()
    mp.spawn(
        main,
        args=(WORLD_SIZE, cfg),
        nprocs=WORLD_SIZE,
        join=True,
    )
