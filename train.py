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
from utils.evaluator import SetEvaluator
from utils.vocab_clip import build_and_sync_vocab_text_embeddings
from dataset import make_dataset  # C_GQA_loader, MIT_states_loader, UT_Zappos_loader, Sampler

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
    model = QuadDec(cfg).to(rank)
    # model = QuadDec4Text(cfg).to(rank)

    logger.start_timer(rank, "vocab embedding")
    t_a, t_o, t_c = build_and_sync_vocab_text_embeddings(
        model.backbone,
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
        ignored_modules=(model.backbone,),
    )
    logger.stop_timer(rank, "load model", "Model architecture initialized")

    criterion = SetCriterion(cfg).to(rank)
    # criterion = SetCriterion2(cfg).to(rank)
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

    # 生成论文可视化
    if cfg.get("vis", False) and rank == 0:
        logger.info("Generating paper visualizations...")
        generate_paper_visualizations(fsdp_model, eval_dataset, cfg, rank)

    dist.destroy_process_group()


def generate_paper_visualizations(model, eval_dataset, cfg, rank):
    """生成论文级可视化：特征图热力图 + 注意力叠加图"""
    from utils.visualizer import generate_paper_visualizations as gen_vis

    if rank != 0:
        return

    vis_dir = os.path.join(cfg.output_dir, "paper_visualizations")
    os.makedirs(vis_dir, exist_ok=True)

    # 使用非分布式的 DataLoader 取少量样本
    from torch.utils.data import DataLoader
    vis_loader = DataLoader(
        eval_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=eval_dataset.collate_fn if hasattr(eval_dataset, 'collate_fn') else None,
    )

    model.eval()
    sample_count = 0
    max_samples = 8

    for batch in vis_loader:
        if sample_count >= max_samples:
            break

        img_path = batch.get("image_paths", [""])[0]
        if not os.path.exists(img_path):
            continue

        single_batch = {k: v.to(rank) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

        with torch.no_grad():
            res = model(single_batch, return_attention=True)

        target_cap = batch.get("captions", [""])[0] if "captions" in batch else ""

        visual_data = {
            "img_path": img_path,
            "target_caption": str(target_cap),
            "pred_caption": f"Sample {sample_count}",
            "words": str(target_cap).split() if target_cap else [],
        }

        # 提取注意力权重
        if "attention" in res and res["attention"]:
            attn_a_list = []
            for a_dict in res["attention"]:
                if "attn_a" in a_dict:
                    attn_a_list.append(a_dict["attn_a"])
            if attn_a_list:
                visual_data["decoder_attn_list"] = attn_a_list

        # 特征图
        if "img_feat" in res and res["img_feat"] is not None:
            visual_data["feature_map"] = res["img_feat"][0].cpu().numpy()

        prefix = f"sample_{sample_count:03d}"
        gen_vis(visual_data, vis_dir, prefix=prefix)
        sample_count += 1

        logger.info(f"Generated visualization {sample_count}/{max_samples}")

    logger.info(f"Paper visualizations saved to {vis_dir}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='./config/default.yaml')
    parser.add_argument('--vis', action='store_true', help='Generate paper visualizations after training')
    args = parser.parse_args()

    path = args.config
    cfg = load_yaml(path)
    cfg.vis = args.vis

    os.makedirs(cfg.output_dir, exist_ok=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = cfg.gpus

    WORLD_SIZE = torch.cuda.device_count()
    mp.spawn(
        main,
        args=(WORLD_SIZE, cfg),
        nprocs=WORLD_SIZE,
        join=True,
    )
