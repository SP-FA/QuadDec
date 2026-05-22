import os
from collections import defaultdict

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.data.distributed import DistributedSampler
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
    FullStateDictConfig,
    StateDictType,
    ShardingStrategy,
)
if torch.__version__ >= "2.4.0": from torch.amp import GradScaler
else:                            from torch.cuda.amp import GradScaler

from model import QuadDec, QuadDec4Text
from utils import load_yaml, get_logger, plot_loss_history
from utils.engine import evaluate
from utils.criterion import SetCriterion, SetCriterion4Text
from utils.evaluator import SetEvaluator
from utils.vocab_clip import build_and_sync_vocab_text_embeddings
from dataset import C_GQA_loader, MIT_states_loader, UT_Zappos_loader, Sampler

logger = get_logger(__name__, "./log", "main.log")


def setup(rank, world_size):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "12355"

    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)


def main(rank, world_size, cfg):
    setup(rank, world_size)

    logger.start_timer(rank, "load data")
    train_dataset = C_GQA_loader("train", cfg.dataset, cfg.split, cfg.ow, cfg.tiny)
    train_sampler = Sampler(train_dataset)
    train_dist_sampler = DistributedSampler(train_sampler, num_replicas=world_size, rank=rank, shuffle=True)
    train_dataloader = DataLoader(
        train_sampler,
        batch_size=cfg.B // world_size,
        sampler=train_dist_sampler,
        num_workers=cfg.num_workers // world_size,
        collate_fn=train_sampler.collate_fn,
        shuffle=False,
        pin_memory=True,
        drop_last=False,
    )
    logger.stop_timer(rank, "load data", "Train Dataset initialized")
    logger.start_timer(rank, "load data")

    eval_dataset = C_GQA_loader("eval", cfg.dataset, "val", cfg.ow, cfg.tiny)
    eval_sampler = Sampler(eval_dataset)
    eval_dist_sampler = DistributedSampler(eval_sampler, num_replicas=world_size, rank=rank, shuffle=False)
    eval_dataloader = DataLoader(
        eval_sampler,
        batch_size=cfg.B // world_size,
        sampler=eval_dist_sampler,
        num_workers=cfg.num_workers // world_size,
        collate_fn=eval_sampler.collate_fn,
        shuffle=False,
        pin_memory=True,
        drop_last=False,
    )
    logger.stop_timer(rank, "load data", "Eval Dataset initialized")
    logger.start_timer(rank, "load model")
    model = QuadDec(cfg).to(rank)
    # model = QuadDec4Text(cfg).to(rank)

    logger.start_timer(rank, "vocab embedding")
    train_vocab_emb = build_and_sync_vocab_text_embeddings(
        model.backbone,
        train_dataset.vocabulary,
        cfg.dim,
        rank,
        world_size,
    )
    eval_vocab_emb = build_and_sync_vocab_text_embeddings(
        model.backbone,
        eval_dataset.vocabulary,
        cfg.dim,
        rank,
        world_size,
    )

    model.set_cls_vocab_embeddings(train_vocab_emb)
    logger.stop_timer(rank, "vocab embedding", "Vocabulary CLIP text embeddings built")

    fsdp_model = FSDP(
        model,
        device_id=rank,
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        use_orig_params=True,
        sync_module_states=True,
        ignored_modules=(model.backbone,),
    )
    logger.stop_timer(rank, "load model", "Model architecture initialized")

    criterion = SetCriterion(cfg).to(rank)
    # criterion = SetCriterion4Text(cfg).to(rank)
    criterion.set_cls_vocab_embeddings(eval_vocab_emb)

    evaluator = SetEvaluator(eval_dataset, cfg).to(rank)
    evaluator.set_cls_vocab_embeddings(eval_vocab_emb)

    if rank == 0: logger.info(f"Loading checkpoint from {cfg.checkpoint}")
    checkpoint = torch.load(cfg.checkpoint, map_location="cpu", weights_only=False)

    # model
    with FSDP.state_dict_type(fsdp_model, StateDictType.FULL_STATE_DICT):
        fsdp_model.load_state_dict(checkpoint["model_state_dict"])
    
    if rank == 0:
        logger.info(f"Evaluating...")
    avg_val_loss, stats = evaluate(
        model=fsdp_model,
        criterion=criterion,
        evaluator=evaluator,
        data_loader = eval_dataloader,
        rank=rank,
        cfg=cfg,
    )
    dist.destroy_process_group()


if __name__ == "__main__":
    path = "./config/default.yaml"
    cfg = load_yaml(path)

    os.makedirs(cfg.output_dir, exist_ok=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = cfg.gpus

    WORLD_SIZE = torch.cuda.device_count()
    mp.spawn(
        main,
        args=(WORLD_SIZE, cfg),
        nprocs=WORLD_SIZE,
        join=True,
    )
