import os

import torch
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

from model import QuadDec, ARTQ, CORE, CSPQ, CEF
from utils import load_yaml, get_logger
from utils.engine import evaluate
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
        v = eval_dataset.vocab
        d = eval_dataset.data_info
        logger.info(
            f"train pair set size: {len(v['train_pair']['set'])}\n"
            f"test  pair set size: {len(v['test_pair']['set'])}\n"
            f"val   pair set size: {len(v['val_pair']['set'])}\n"
            f"all   pair set size: {len(v['all_pair']['set'])}\n"
            f"train data number: {len(d['train'])}\n"
            f"test  data number: {len(d['test'])}\n"
            f"val   data number: {len(d['val'])}\n"
        )

    eval_sampler = DistributedSampler(eval_dataset, num_replicas=world_size, rank=rank, shuffle=False)
    local_workers = cfg.num_workers // world_size
    eval_dataloader = DataLoader(
        eval_dataset,
        batch_size=cfg.B // world_size,
        sampler=eval_sampler,
        num_workers=local_workers,
        collate_fn=eval_dataset.collate_fn,
        shuffle=False,
        pin_memory=True,
        drop_last=False,
        # persistent_workers / prefetch_factor 仅在有 worker 子进程时合法
        **({"persistent_workers": True,
            "prefetch_factor": 4,
            "multiprocessing_context": "spawn"} if local_workers > 0 else {}),
    )
    logger.stop_timer(rank, "load data", "Train Dataset initialized")
    logger.start_timer(rank, "load model")

    if cfg.model_name == "artq": model = ARTQ(cfg).to(rank)
    elif cfg.model_name == "core": model = CORE(cfg).to(rank)
    elif cfg.model_name == "cspq": model = CSPQ(cfg).to(rank)
    elif cfg.model_name == "cef": model = CEF(cfg).to(rank)
    else: model = QuadDec(cfg).to(rank)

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
    eval_dataset.set_vocab_embeddings(t_a, t_o, t_c)
    logger.stop_timer(rank, "vocab embedding", "Vocabulary CLIP text embeddings built")

    fsdp_model = FSDP(
        model,
        device_id=rank,
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        use_orig_params=True,
        sync_module_states=True,
    )
    logger.stop_timer(rank, "load model", "Model architecture initialized")

    evaluator = SetEvaluator(eval_dataset, cfg).to(rank)
    evaluator.set_vocab_embeddings(eval_dataset.vocab_embed["all"])

    if rank == 0: logger.info(f"Loading checkpoint from {cfg.checkpoint}")
    checkpoint = torch.load(cfg.checkpoint, map_location="cpu", weights_only=False)

    # model (tolerant: 旧 checkpoint 可能带有已删除的死参数)
    with FSDP.state_dict_type(fsdp_model, StateDictType.FULL_STATE_DICT):
        own = fsdp_model.state_dict()
        matched = {
            k: v for k, v in checkpoint["model_state_dict"].items()
            if k in own and own[k].shape == v.shape
        }
        own.update(matched)
        fsdp_model.load_state_dict(own)
    if rank == 0:
        n_skipped = len(checkpoint["model_state_dict"]) - len(matched)
        if n_skipped:
            logger.info(
                f"Checkpoint: skipped {n_skipped} retired parameter(s) "
                f"not present in the current model"
            )
    
    # 训练期 bank：默认复用 train.py 同目录保存的统计量（只查询、不再累积）
    if (cfg.get("memory_bank_train", False)
            and not cfg.get("memory_bank_ckpt", "")):
        bank_path = os.path.join(os.path.dirname(cfg.checkpoint), "memory_bank.pth")
        if os.path.exists(bank_path):
            cfg["memory_bank_ckpt"] = bank_path
            if rank == 0:
                logger.info(f"Using training-time memory bank: {bank_path}")

    if rank == 0:
        logger.info(f"Evaluating...")
    stats = evaluate(
        model=fsdp_model,
        evaluator=evaluator,
        data_loader=eval_dataloader,
        rank=rank,
        cfg=cfg,
        all_id_pair=eval_dataset.vocab["all_id_pair"],
    )
    dist.destroy_process_group()


if __name__ == "__main__":
    path = "./config/default.yaml"
    cfg = load_yaml(path)

    # 与 train.py 保持一致：cfg.dim 与 model 专属配置项同样要提升到顶层，
    # 否则 CORE(cfg) 会在 cfg.dim 上 AttributeError。
    if cfg.clip_arch == "ViT-B/32": cfg.dim = 512
    else:                           cfg.dim = 768
    model_cfg = cfg[cfg.model_name]
    for key, value in model_cfg.items():
        cfg[key] = value

    os.makedirs(cfg.output_dir, exist_ok=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = cfg.gpus
    # os.environ.setdefault("NCCL_P2P_DISABLE", "1")

    WORLD_SIZE = torch.cuda.device_count()
    # mp.set_start_method('fork', force=True)   # force=True 覆盖已有设置
    mp.spawn(
        main,
        args=(WORLD_SIZE, cfg),
        nprocs=WORLD_SIZE,
        join=True,
    )
