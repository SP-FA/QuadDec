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
    vis_state=None,
):
    model.train()
    criterion.train()

    num_batches = len(data_loader)
    epoch_loss_meters = {}

    lambda_lb = cfg.get("lambda_load_balance", 0.01)

    logger1.start_timer(rank, "train time")
    for i, batch in enumerate(data_loader):
        logger1.start_timer(rank, "batch time")
        with autocast(device_type="cuda", enabled=cfg.use_amp):
            res = model(batch)
            loss_dict = criterion(res, batch, model)

        # 负载均衡损失：从 decoder 各层收集 _lb_loss
        lb_loss = torch.tensor(0.0, device=next(model.parameters()).device)
        try:
            # 访问 decoder 的所有层
            decoder = model.module.image.decoder if hasattr(model, 'module') else model.image.decoder
            lb_losses = []
            for layer in decoder.layers:
                if hasattr(layer, '_lb_loss') and layer._lb_loss is not None:
                    lb_losses.append(layer._lb_loss)
            if lb_losses:
                lb_loss = torch.stack(lb_losses).mean()
        except Exception:
            pass
        
        loss_dict["loss_lb"] = lb_loss * lambda_lb
        
        # 处理 loss
        total = loss_dict["total_loss"] + loss_dict["loss_lb"]
        total.backward()
        optimizer.step()
        optimizer.zero_grad()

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

        # ★ All ranks must participate in the FSDP vis forward to keep
        # NCCL collectives in sync. Only rank 0 saves results internally.
        if cfg.vis is True and vis_state is not None:
            vis_freq = getattr(cfg, "vis_freq", -1)
            if vis_freq > 0 and E % vis_freq == 0 and i == 0:
                if rank == 0:
                    vis_state["last_vis_epoch"] = E
                _run_training_vis(model, batch, cfg, E, rank)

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


def _run_training_vis(model, batch, cfg, epoch: int, rank: int):
    """
    在训练循环内执行可视化前向并生成热力图。

    为避免 FSDP 状态冲突，使用 no_grad + 独立前向。
    仅 rank 0 调用此函数。
    """
    from utils.visualizer import generate_training_visualizations

    vis_samples = getattr(cfg, "vis_samples", 2)
    output_dir = getattr(cfg, "output_dir", "./output")

    # 构建 vis_samples 个样本的子 batch
    vis_batch = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            vis_batch[k] = v[:vis_samples]
        elif isinstance(v, list):
            vis_batch[k] = v[:vis_samples]
        else:
            vis_batch[k] = v

    try:
        generate_training_visualizations(
            model=model,
            batch=vis_batch,
            output_dir=output_dir,
            epoch=epoch,
            max_samples=vis_samples,
            rank=rank,
        )
    except Exception as e:
        logger1.warning(f"[Vis] Visualization at epoch {epoch} failed: {e}")


def evaluate(
    model,
    evaluator,
    data_loader,
    rank,
    cfg,
):
    model.eval()
    num_batches = len(data_loader)
    if rank == 0:
        all_logits = []
        all_gt = {
            "a_label": [],
            "o_label": [],
            "c_label": [],
        }

    logger2.start_timer(rank, "eval time")
    for i, batch in enumerate(data_loader):
        logger2.start_timer(rank, "batch time")
        with torch.no_grad():
            res = model(batch)
            logits = evaluator.final_logits(res, model)

            # gather logits + labels from all GPUs
            local_bs = logits.shape[0]
            bs_tensor = torch.tensor(
                [local_bs],
                device=logits.device,
                dtype=torch.long,
            )

            gathered_bs = [
                torch.zeros_like(bs_tensor)
                for _ in range(dist.get_world_size())
            ]
            dist.all_gather(gathered_bs, bs_tensor)
            gathered_bs = [x.item() for x in gathered_bs]
            max_bs = max(gathered_bs)

            def pad_tensor(x):
                if x.shape[0] == max_bs: return x
                pad_shape = (max_bs - x.shape[0], *x.shape[1:])
                padding = torch.zeros(
                    pad_shape,
                    dtype=x.dtype,
                    device=x.device,
                )
                return torch.cat([x, padding], dim=0)

            logits_pad = pad_tensor(logits)
            attr_pad = pad_tensor(batch["attr_label"]).to(logits.device)
            obj_pad = pad_tensor(batch["obj_label"]).to(logits.device)
            pair_pad = pad_tensor(batch["pair_label"]).to(logits.device)

            gathered_logits = [
                torch.zeros_like(logits_pad)
                for _ in range(dist.get_world_size())
            ]
            gathered_attr = [
                torch.zeros_like(attr_pad)
                for _ in range(dist.get_world_size())
            ]
            gathered_obj = [
                torch.zeros_like(obj_pad)
                for _ in range(dist.get_world_size())
            ]
            gathered_pair = [
                torch.zeros_like(pair_pad)
                for _ in range(dist.get_world_size())
            ]
            dist.all_gather(gathered_logits, logits_pad)
            dist.all_gather(gathered_attr, attr_pad)
            dist.all_gather(gathered_obj, obj_pad)
            dist.all_gather(gathered_pair, pair_pad)

            # remove padding
            if rank == 0:
                logits_list = []
                attr_list = []
                obj_list = []
                pair_list = []

                for j in range(dist.get_world_size()):
                    bs = gathered_bs[j]

                    logits_list.append(gathered_logits[j][:bs])
                    attr_list.append(gathered_attr[j][:bs])
                    obj_list.append(gathered_obj[j][:bs])
                    pair_list.append(gathered_pair[j][:bs])

                all_logits.append(torch.cat(logits_list))
                all_gt["a_label"].append(torch.cat(attr_list))
                all_gt["o_label"].append(torch.cat(obj_list))
                all_gt["c_label"].append(torch.cat(pair_list))

        elapsed = logger2.stop_timer(rank, "batch time")
        if rank == 0:
            if i % cfg.print_freq == 0 or i == num_batches - 1:
                logger2.info(
                    f"[{i}/{num_batches - 1}] "
                    f"batch time: {elapsed:.3f}s "
                )
    elapsed = logger2.stop_timer(rank, "eval time")
    
    if rank == 0:
        all_logits = torch.cat(all_logits, dim=0)
        all_gt["a_label"] = torch.cat(all_gt["a_label"]).to(all_logits.device)
        all_gt["o_label"] = torch.cat(all_gt["o_label"]).to(all_logits.device)
        all_gt["c_label"] = torch.cat(all_gt["c_label"]).to(all_logits.device)

        stats = evaluator(all_logits, all_gt)
        logger2.info(
            f"--- Evaluation ---\n"
            f"    Eval time: {elapsed:.3f}\n"
            f"    AUC: {stats['AUC']:.4f}\n"
            f"    HM: {stats['HM']:.4f}\n"
            f"    Seen: {stats['Seen']:.4f}\n"
            f"    Unseen: {stats['Unseen']:.4f}\n"
            f"    Attr Acc: {stats['a_acc']:.4f}\n"
            f"    Obj Acc: {stats['o_acc']:.4f}"
        )
    else:
        stats = None
    return stats
