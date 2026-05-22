import torch
import torch.distributed as dist
if torch.__version__ >= "2.0.0": from torch.amp import autocast
else:                            from torch.cuda.amp import autocast

from utils import get_logger

logger1 = get_logger(__name__, "./log/engine", "train.log")
logger2 = get_logger(__name__, "./log/engine", "eval.log")


def train_one_epoch(
    model,
    criterion,
    optimizer,
    data_loader,
    rank,
    E,
    cfg,
):
    model.train()
    criterion.train()

    num_batches = len(data_loader)
    epoch_loss_meters = {}

    logger1.start_timer(rank, "train time")
    for i, batch in enumerate(data_loader):
        logger1.start_timer(rank, "batch time")
        with autocast(device_type="cuda", enabled=cfg.use_amp):
            res = model(batch)
            loss_dict = criterion(res, batch)
        
        # 处理 loss
        for k, v in loss_dict.items():
            if "total_loss" in k: v.backward()
            optimizer.step()
        
        if dist.is_initialized():
            for p in criterion.parameters():
                if p.requires_grad:
                    dist.all_reduce(p.data, op=dist.ReduceOp.SUM)
                    p.data /= dist.get_world_size()
        
        with torch.no_grad():
            loss_names = sorted(loss_dict.keys())
            all_losses_tensor = torch.stack([loss_dict[k].detach() for k in loss_names])
            dist.all_reduce(all_losses_tensor, op=dist.ReduceOp.SUM)
            all_losses_tensor /= dist.get_world_size()
            reduced_loss_dict = {name: all_losses_tensor[i].item() for i, name in enumerate(loss_names)}

        elapsed = logger1.stop_timer(rank, "batch time")
        if rank == 0:
            if not epoch_loss_meters:
                epoch_loss_meters["total_loss"] = 0.0
                for k in loss_dict.keys():
                    epoch_loss_meters[k] = 0.0
            
            for k, v in reduced_loss_dict.items():
                epoch_loss_meters[k] += v
            
            if i % cfg.print_freq == 0 or i == num_batches - 1:
                loss_str = f"loss: {reduced_loss_dict['total_loss']:.4f} ("
                for k, v in reduced_loss_dict.items():
                    loss_str += f"{k}: {v:.3f} "
                loss_str += ")"

                logger1.info(
                    f"E: [{E}] [{i}/{num_batches - 1}] "
                    f"{loss_str} "
                    f"batch time: {elapsed:.3f}s "
                    f"lr: {optimizer.param_groups[0]['lr']:.6f} "
                )
    elapsed = logger1.stop_timer(rank, "train time")

    avg_loss = 0
    if rank == 0:
        avg_loss = {k: v / num_batches for k, v in epoch_loss_meters.items()}
        logger1.info(
            f"--- Train Epoch: [{E}] ---\n"
            f"    Avg Loss: {avg_loss['total_loss']:.4f}\n"
            f"    LR: {optimizer.param_groups[0]['lr']}\n"
            f"    Train time: {elapsed:.3f}"
        )
    return avg_loss


def evaluate(
    model,
    criterion,
    evaluator,
    data_loader,
    rank,
    cfg,
):
    model.eval()
    criterion.eval()

    num_batches = len(data_loader)
    epoch_loss_meters = {}
    if rank == 0:
        all_logits = []
        all_gt = {
            "a": [],
            "o": [],
            "c": [],
            "a_label": [],
            "o_label": [],
            "c_label": [],
        }

    logger2.start_timer(rank, "eval time")
    for i, batch in enumerate(data_loader):
        logger2.start_timer(rank, "batch time")
        with torch.no_grad():
            res = model(batch)
            loss_dict = criterion(res, batch)
            logits = evaluator.final_logits(res)

            if rank == 0:
                all_logits.append([logits])
                all_gt["a"].append(batch["attr"])
                all_gt["o"].append(batch["obj"])
                all_gt["c"].append(batch["comp"])
                all_gt["a_label"].append(batch["attr_label"])
                all_gt["o_label"].append(batch["obj_label"])
                all_gt["c_label"].append(batch["pair_label"])

            loss_names = sorted(loss_dict.keys())
            all_losses_tensor = torch.stack([loss_dict[k].detach() for k in loss_names])
            dist.all_reduce(all_losses_tensor, op=dist.ReduceOp.SUM)
            all_losses_tensor /= dist.get_world_size()
            reduced_loss_dict = {name: all_losses_tensor[i].item() for i, name in enumerate(loss_names)}

        elapsed = logger2.stop_timer(rank, "batch time")
        if rank == 0:
            if not epoch_loss_meters:
                epoch_loss_meters["total_loss"] = 0.0
                for k in loss_dict.keys():
                    epoch_loss_meters[k] = 0.0
            
            for k, v in reduced_loss_dict.items():
                epoch_loss_meters[k] += v
            
            logger1.info(
                f"[{i}/{num_batches - 1}] "
                f"batch time: {elapsed:.3f}s "
            )
    all_logits = torch.cat(all_logits, dim=0)
    elapsed = logger2.stop_timer(rank, "eval time")
    
    avg_loss = 0
    if rank == 0:
        all_gt["a_label"] = torch.cat(all_gt["a_label"]).to(all_logits.device)
        all_gt["o_label"] = torch.cat(all_gt["o_label"]).to(all_logits.device)
        all_gt["c_label"] = torch.cat(all_gt["c_label"]).to(all_logits.device)

        stats = evaluator(all_logits, all_gt)

        result = ""
        for key in ["best_seen", "best_unseen", "best_hm", "AUC", "attr_acc", "obj_acc"]:
            result = result + key + "  " + str(round(stats[key], 4)) + "| "
        logger2.info(result)

        logger2.info({
            "AUC": stats['AUC'], 
            "HM": stats['best_hm'], 
            'Seen': stats['best_seen'],
            'Unseen': stats['best_unseen'],
        })

        avg_loss = {k: v / num_batches for k, v in epoch_loss_meters.items()}
        logger2.info(
            f"--- Evaluation ---\n"
            f"    Avg Loss: {avg_loss['total_loss']:.4f}\n"
            f"    Eval time: {elapsed:.3f}"
        )
    return avg_loss, stats
