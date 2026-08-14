import copy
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

from model import QuadDec, ARTQ, CORE, CSPQ, CEF  # , QuadDec4Text
from utils import load_yaml, get_logger, plot_loss_history
from utils.engine import evaluate
from utils.criterions.criterion import SetCriterion # , SetCriterion4Text
from utils.evaluator import SetEvaluator
from utils.vocab_clip import build_and_sync_vocab_text_embeddings
from dataset import make_dataset  # CGQADataset, MITStatesDataset, UTZapposDataset  # , Sampler

logger = get_logger(__name__, "./log", "main.log")


def setup(rank, world_size):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "12355"

    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)


def main(rank, world_size, cfg):
    setup(rank, world_size)

    logger.start_timer(rank, "load data")
    train_dataset, eval_dataset = make_dataset("C_GQA", cfg.dataset, cfg.train_split, cfg.eval_split, cfg.ow)
    
    if rank == 0:
        logger.info(
            f"train pair set size: {len(eval_dataset.vocab["train_pair"]["set"])}\n"
            f"test  pair set size: {len(eval_dataset.vocab["test_pair" ]["set"])}\n"
            f"val   pair set size: {len(eval_dataset.vocab["val_pair"  ]["set"])}\n"
            f"all   pair set size: {len(eval_dataset.vocab["all_pair" ]["set"])}\n"
            f"train data number: {len(eval_dataset.data_info["train"])}\n"
            f"test  data number: {len(eval_dataset.data_info["test" ])}\n"
            f"val   data number: {len(eval_dataset.data_info["val"  ])}\n"
        )

    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=cfg.B // world_size,
        sampler=train_sampler,
        num_workers=cfg.num_workers // world_size,
        collate_fn=train_dataset.collate_fn,
        shuffle=False,
        pin_memory=True,
        drop_last=False,
    )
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
    logger.stop_timer(rank, "load data", "Train Dataset initialized")
    logger.start_timer(rank, "load model")

    if cfg.model_name == "artq": model = ARTQ(cfg).to(rank)
    elif cfg.model_name == "core": model = CORE(cfg).to(rank)
    elif cfg.model_name == "cspq": model = CSPQ(cfg).to(rank)
    elif cfg.model_name == "cef": model = CEF(cfg).to(rank)
    else: model = QuadDec(cfg).to(rank)
    # model = QuadDec4Text(cfg).to(rank)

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
    model.set_vocab_embeddings(train_dataset.vocab_embed["train"])
    logger.stop_timer(rank, "vocab embedding", "Vocabulary CLIP text embeddings built")

    fsdp_model = FSDP(
        model,
        device_id=rank,
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        use_orig_params=True,
        sync_module_states=True,
    )
    logger.stop_timer(rank, "load model", "Model architecture initialized")

    criterion = SetCriterion(cfg).to(rank)
    # criterion = SetCriterion4Text(cfg).to(rank)
    criterion.set_vocab_embeddings(eval_dataset.vocab_embed["train"])

    evaluator = SetEvaluator(eval_dataset, cfg).to(rank)
    evaluator.set_vocab_embeddings(eval_dataset.vocab_embed["all"])

    if rank == 0: logger.info(f"Loading checkpoint from {cfg.checkpoint}")
    checkpoint = torch.load(cfg.checkpoint, map_location="cpu", weights_only=False)

    # model
    with FSDP.state_dict_type(fsdp_model, StateDictType.FULL_STATE_DICT):
        fsdp_model.load_state_dict(checkpoint["model_state_dict"])
    
    if rank == 0:
        logger.info(f"Evaluating...")
    stats = evaluate(
        model=fsdp_model,
        evaluator=evaluator,
        data_loader=eval_dataloader,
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
    # mp.set_start_method('fork', force=True)   # force=True 覆盖已有设置
    mp.spawn(
        main,
        args=(WORLD_SIZE, cfg),
        nprocs=WORLD_SIZE,
        join=True,
    )
