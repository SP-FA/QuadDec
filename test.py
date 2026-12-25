import os

# 推理产物单独放到 log/<git 分支>/test/，避免覆盖训练日志。
# 必须在 import utils.engine 之前设置（engine 的 logger 在 import 时创建）。
os.environ.setdefault("QUADDEC_RUN_TASK", "test")

import torch
from torch.utils.data import DataLoader
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.data.distributed import DistributedSampler
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
    StateDictType,
    ShardingStrategy,
)
from torch.nn.parallel import DistributedDataParallel as DDP

from model import CORE, CSPQ
from utils import get_logger, load_matching_state_dict, load_yaml, worker_loader_kwargs
from utils.engine import evaluate
from utils.runlog import (
    get_run_id,
    get_run_paths,
    prepare_run_dir,
    resolve_output_path,
)
from utils.run_summary import append_run_summary
from utils.evaluator import SetEvaluator
from utils.vocab_clip import build_and_sync_vocab_text_embeddings
from dataset import make_dataset  # CGQADataset, MITStatesDataset, UTZapposDataset  # , Sampler

RUN_PATHS = prepare_run_dir()
logger = get_logger(__name__, RUN_PATHS.root, "run.log")


def setup(rank, world_size):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "12355"

    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)


def main(rank, world_size, cfg):
    setup(rank, world_size)

    logger.start_timer(rank, "load data")
    _, eval_dataset = make_dataset(
        cfg.get("dataset_name", "C_GQA"), cfg.dataset,
        cfg.train_split, cfg.eval_split, cfg.ow)
    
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
        collate_fn=eval_dataset.collate_fn,
        shuffle=False,
        pin_memory=True,
        drop_last=False,
        **worker_loader_kwargs(local_workers),
    )
    logger.stop_timer(rank, "load data", "Train Dataset initialized")
    logger.start_timer(rank, "load model")

    if cfg.model_name == "core":   model = CORE(cfg).to(rank)
    elif cfg.model_name == "cspq": model = CSPQ(cfg).to(rank)
    else: raise ValueError(f"Unknown model_name={cfg.model_name!r}")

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

    # 分布式包装：遵循 cfg.distributed（ddp | fsdp，默认 ddp）
    backend = str(cfg.get("distributed", "ddp")).lower()
    if world_size <= 1:
        fsdp_model = model
    elif backend == "fsdp":
        fsdp_model = FSDP(
            model,
            device_id=rank,
            sharding_strategy=ShardingStrategy.FULL_SHARD,
            use_orig_params=True,
            sync_module_states=True,
        )
    else:
        fsdp_model = DDP(
            model,
            device_ids=[rank] if torch.cuda.is_available() else None,
            output_device=rank if torch.cuda.is_available() else None,
            broadcast_buffers=True,
        )
    logger.stop_timer(rank, "load model", "Model architecture initialized")

    evaluator = SetEvaluator(eval_dataset, cfg).to(rank)
    evaluator.set_vocab_embeddings(eval_dataset.vocab_embed["all"])

    if rank == 0: logger.info(f"Loading checkpoint from {cfg.checkpoint}")
    checkpoint = torch.load(cfg.checkpoint, map_location="cpu", weights_only=False)

    # model (tolerant: 旧 checkpoint 可能带有已删除的死参数)
    if isinstance(fsdp_model, FSDP):
        with FSDP.state_dict_type(fsdp_model, StateDictType.FULL_STATE_DICT):
            _, n_skipped = load_matching_state_dict(
                fsdp_model, checkpoint["model_state_dict"])
    else:
        base_model = fsdp_model.module if hasattr(fsdp_model, "module") else fsdp_model
        _, n_skipped = load_matching_state_dict(
            base_model, checkpoint["model_state_dict"])
    if rank == 0 and n_skipped:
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

    # 推理结束：从统一日志中提取指标并追加到 summary.log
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
    path = "./config/default.yaml"
    cfg = load_yaml(path)
    cfg["_config_path"] = path

    # 与 train.py 保持一致：cfg.dim 与 model 专属配置项同样要提升到顶层，
    # 否则 CORE(cfg) 会在 cfg.dim 上 AttributeError。
    if cfg.clip_arch == "ViT-B/32": cfg.dim = 512
    else:                           cfg.dim = 768
    model_cfg = cfg[cfg.model_name]
    for key, value in model_cfg.items():
        cfg[key] = value

    # 推理产物统一写进 run 目录（默认 log/<branch>/test/）
    run_paths = prepare_run_dir()
    cfg.output_dir = str(run_paths.output_dir)
    if cfg.get("checkpoint"):
        cfg.checkpoint = resolve_output_path(cfg.checkpoint, run_paths)
    if cfg.get("memory_bank_ckpt"):
        cfg["memory_bank_ckpt"] = resolve_output_path(
            cfg["memory_bank_ckpt"], run_paths)
    os.environ["CUDA_VISIBLE_DEVICES"] = cfg.gpus
    # os.environ.setdefault("NCCL_P2P_DISABLE", "1")

    # 固定 run id 并传给 spawn 出来的子进程，保证写总结的幂等键一致
    run_id = get_run_id()
    os.environ.setdefault("QUADDEC_RUN_ID", run_id)

    logger.info(
        f"Run directory: {run_paths.root}\n"
        f"  run id:   {run_id}\n"
        f"  run log:  {run_paths.run_log}\n"
        f"  output:   {run_paths.output_dir}"
    )

    WORLD_SIZE = torch.cuda.device_count()
    # mp.set_start_method('fork', force=True)   # force=True 覆盖已有设置
    mp.spawn(
        main,
        args=(WORLD_SIZE, cfg),
        nprocs=WORLD_SIZE,
        join=True,
    )
