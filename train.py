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

from model import QuadDec
from utils import load_yaml, get_logger, plot_loss_history
from utils.engine import train_one_epoch, evaluate
from utils.criterion import SetCriterion
from utils.vocab_clip import build_and_sync_vocab_text_embeddings
from dataset import CGQADataset, MITStatesDataset, UTZapposDataset, Sampler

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


def main(rank, world_size, cfg):
    setup(rank, world_size)

    logger.start_timer(rank, "load data")
    train_dataset = CGQADataset(cfg.dataset, cfg.split, cfg.ow, cfg.tiny)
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

    eval_dataset = CGQADataset(cfg.dataset, "val", cfg.ow, cfg.tiny)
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




    attr2idx = train_sampler.dataset.vocabulary["attr"]["str2id"]
    obj2idx = train_sampler.dataset.vocabulary["obj"]["str2id"]
    pairs = train_sampler.dataset.vocabulary["pair"]["set"]

    train_pairs = torch.tensor([(attr2idx[attr], obj2idx[obj])
                                for attr, obj in pairs]).cuda()
    
    allattrs = train_sampler.dataset.vocabulary["attr"]["set"]
    allobj = train_sampler.dataset.vocabulary["obj"]["set"]
    classes = [cla.replace(".", " ").lower() for cla in allobj]
    attributes = [attr.replace(".", " ").lower() for attr in allattrs]
    offset = len(attributes)




    model = QuadDec(
        cfg,
        attributes,
        classes,
        offset,
    ).to(rank)
    # cls_vocab_emb = None
    # if cfg.use_cls:
    #     logger.start_timer(rank, "vocab embedding")
    #     cls_vocab_emb = build_and_sync_vocab_text_embeddings(
    #         model.backbone,
    #         train_dataset.vocabulary,
    #         cfg.dim,
    #         rank,
    #         world_size,
    #         B=cfg.B,
    #     )
    #     logger.stop_timer(rank, "vocab embedding", "Vocabulary CLIP text embeddings built")

    fsdp_model = FSDP(
        model,
        device_id=rank,
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        use_orig_params=True,
        sync_module_states=True,
        ignored_modules=(model.backbone,),
    )
    criterion = SetCriterion(cfg).to(rank)
    # if cfg.use_cls and cls_vocab_emb is not None:
    #     t_a, t_o, t_c = cls_vocab_emb
    #     criterion.set_cls_vocab_embeddings(t_a, t_o, t_c)
    logger.stop_timer(rank, "load model", "Model architecture initialized")

    optimizer, scheduler = setup_optimizer(fsdp_model, cfg)

    start_epoch = 0
    history = defaultdict(list)
    if cfg.resume:
        if rank == 0: logger.info(f"Loading checkpoint from {cfg.resume}")
        checkpoint = torch.load(cfg.resume, map_location="cpu")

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

    if rank == 0: logger.info(f"Start training on {world_size} GPUs with FSDP...")


    for E in range(start_epoch, cfg.epochs):
        fsdp_model.train()
        fsdp_model.backbone.eval()

        train_dist_sampler.set_epoch(E)
        eval_dist_sampler.set_epoch(E)

        avg_loss = train_one_epoch(
            model=fsdp_model,
            criterion=criterion,
            optimizer=optimizer,
            data_loader=train_dataloader,
            E=E,
            rank=rank,
            cfg=cfg,
            train_pairs=train_pairs,
        )
        scheduler.step()
        if rank == 0:
            for k, v in avg_loss.items():
                history[k].append(v)
        
        # if (E + 1) % cfg.eval_freq == 0 or (E + 1) == cfg.epochs:
        #     avg_val_loss = evaluate(
        #         model=fsdp_model,
        #         criterion=criterion,
        #         data_loader = eval_dataloader,
        #         rank=rank,
        #         cfg=cfg,
        #     )
        #     if rank == 0:
        #         for k, v in avg_val_loss.items():
        #             k = f"val_{k}"
        #             history[k].append(v)
        
        if (E + 1) % cfg.save_freq == 0 or (E + 1) == cfg.epochs:
            save_policy = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
            with FSDP.state_dict_type(fsdp_model, StateDictType.FULL_STATE_DICT, save_policy):
                cpu_state = fsdp_model.state_dict()
            
            if rank == 0:
                checkpoint_path = os.path.join(cfg.output_dir, f"checkpoint/checkpoint_epoch_{E}.pth")
                os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
                torch.save({
                    "epoch": E,
                    "model_state_dict": cpu_state,
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "loss": history,
                    "cfg": cfg,
                }, checkpoint_path)
                logger.info(f"Model saved to {checkpoint_path}")
    if len(history) > 0 and rank == 0:
        plot_loss_history(history, cfg.output_dir)
        plot_loss_history(history, cfg.output_dir, is_eval=True)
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
