import os
from datetime import datetime

import torch
import torch.distributed as dist
import time
if torch.__version__ >= "2.0.0": from torch.amp import autocast
else:                            from torch.cuda.amp import autocast

from utils import get_logger, get_viz_path, vocab_logits
from utils.vis_sparse import visualize_sparse_patches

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
    if hasattr(model, "set_epoch"):
        model.set_epoch(E)

    num_batches = len(data_loader)
    epoch_loss_meters = {}

    # 动态 k 统计累计（跨 epoch 平均用）
    k_epoch_sum, k_epoch_cnt = 0.0, 0
    k_epoch_min, k_epoch_max = float("inf"), -1

    lambda_lb = cfg.get("lambda_load_balance", 0.01)

    logger1.start_timer(rank, "train time")
    for i, batch in enumerate(data_loader):
        logger1.start_timer(rank, "batch time")
        t0 = time.perf_counter()
        with autocast(device_type="cuda", enabled=cfg.use_amp):
            res = model(batch)
            loss_dict = criterion(res, batch, model)
        t_fwd = time.perf_counter()

        # # 处理 loss
        total = loss_dict["total_loss"]
        total.backward()
        t_bwd = time.perf_counter()
        optimizer.step()
        optimizer.zero_grad()
        t_opt = time.perf_counter()

        with torch.no_grad():
            loss_names = sorted(loss_dict.keys())
            all_losses_tensor = torch.stack([loss_dict[k].detach() for k in loss_names])
            dist.all_reduce(all_losses_tensor, op=dist.ReduceOp.SUM)
            all_losses_tensor /= dist.get_world_size()
            reduced_loss_dict = {name: all_losses_tensor[i].item() for i, name in enumerate(loss_names)}

            # --- 动态 k 统计：每步累计，打印步做跨卡 all-reduce ---
            dyn_k = None
            _gs = res.get("gate_stats", None)
            if _gs and "k_mean" in _gs[0]:
                _g0 = _gs[0]
                _bs = batch["image"].shape[0]
                k_epoch_sum += _g0["k_mean"] * _bs
                k_epoch_cnt += _bs
                k_epoch_min = min(k_epoch_min, _g0["k_min"])
                k_epoch_max = max(k_epoch_max, _g0["k_max"])
                if i % cfg.print_freq == 0 or i == num_batches - 1:
                    _dev = all_losses_tensor.device
                    _t = torch.tensor([_g0["k_mean"], _g0["degen"]], device=_dev)
                    dist.all_reduce(_t, op=dist.ReduceOp.SUM)
                    _t /= dist.get_world_size()
                    _tmin = torch.tensor([float(_g0["k_min"])], device=_dev)
                    _tmax = torch.tensor([float(_g0["k_max"])], device=_dev)
                    dist.all_reduce(_tmin, op=dist.ReduceOp.MIN)
                    dist.all_reduce(_tmax, op=dist.ReduceOp.MAX)
                    dyn_k = dict(
                        mean=_t[0].item(),
                        min=int(_tmin[0].item()),
                        max=int(_tmax[0].item()),
                        degen=_t[1].item(),
                    )

        elapsed = logger1.stop_timer(rank, "batch time") 
        if rank == 0:
            if not epoch_loss_meters:
                epoch_loss_meters["total_loss"] = 0.0
                for k in loss_dict.keys():
                    epoch_loss_meters[k] = 0.0
            
            for k, v in reduced_loss_dict.items():
                epoch_loss_meters[k] += v
            
            if i % cfg.print_freq == 0 or i == num_batches - 1:
                # logger1.info(
                #     f"E: [{E}] [{i}/{num_batches - 1}] "
                #     f"fwd={t_fwd - t0:.3f}s bwd={t_bwd - t_fwd:.3f}s "
                #     f"opt={t_opt - t_bwd:.3f}s"
                # )
                
                loss_str = f"loss: {reduced_loss_dict['total_loss']:.4f} ("
                for k, v in reduced_loss_dict.items():
                    loss_str += f"{k}: {v:.3f} "
                loss_str += ")"

                gate_info = ""
                gs = res.get("gate_stats", None)
                if gs is not None and len(gs) >= 1:
                    g0 = gs[0]
                    # Gate diagnostics (multi-round only)
                    if len(gs) >= 2 and "gate_mean" in g0:
                        g1 = gs[1]
                        gate_info = (
                            f"gate_r0=[μ:{g0['gate_mean']:.3f} σ:{g0['gate_std']:.3f} "
                            f"z:{g0['gate_zero_frac']:.2f} Δ:{g0['delta_norm']:.3f}] "
                            f"gate_r1=[μ:{g1['gate_mean']:.3f} σ:{g1['gate_std']:.3f} "
                            f"z:{g1['gate_zero_frac']:.2f} Δ:{g1['delta_norm']:.3f}]"
                        )
                    # Per-layer score distribution (round 0 only)
                    n_layers = sum(1 for k in g0 if k.startswith("L") and k.endswith("_mean"))
                    if n_layers >= 2:
                        means = [f"{g0[f'L{li}_mean']:.3f}" for li in range(n_layers)]
                        kfracs = [f"{g0[f'L{li}_k%']:.2f}" for li in range(n_layers)]
                        focus  = [f"{g0[f'L{li}_foc']:.3f}" for li in range(n_layers)]
                        gate_info += f" layer_μ=[{','.join(means)}] layer_k%=[{','.join(kfracs)}] layer_foc=[{','.join(focus)}]"
                    # 末层阈值动态 k 统计（跨卡平均）
                    if dyn_k is not None:
                        gate_info += (
                            f" dyn_k=[μ:{dyn_k['mean']:.2f} "
                            f"min:{dyn_k['min']} max:{dyn_k['max']} "
                            f"degen:{dyn_k['degen']:.2f}]"
                        )

                # Query fusion gate diagnostics (rounds==1 minimal model)
                af_mean = res.get("ao_fusion_mean", None)
                if af_mean is not None:
                    gate_info += f" ao_fusion=[μ:{af_mean:.3f} σ:{res['ao_fusion_std']:.3f}]"

                logger1.info(
                    f"E: [{E}] [{i}/{num_batches - 1}] "
                    f"{loss_str} "
                    f"batch time: {elapsed:.3f}s "
                    f"lr: {optimizer.param_groups[0]['lr']:.6f} "
                    f"{gate_info}"
                )
    elapsed = logger1.stop_timer(rank, "train time")

    # --- 动态 k：epoch 平均（跨卡） ---
    avg_k_info = ""
    if k_epoch_cnt > 0:
        _dev = (
            torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available() else torch.device("cpu")
        )
        _t = torch.tensor([k_epoch_sum, float(k_epoch_cnt)], device=_dev, dtype=torch.float64)
        dist.all_reduce(_t, op=dist.ReduceOp.SUM)
        _tmin = torch.tensor([float(k_epoch_min)], device=_dev, dtype=torch.float64)
        _tmax = torch.tensor([float(k_epoch_max)], device=_dev, dtype=torch.float64)
        dist.all_reduce(_tmin, op=dist.ReduceOp.MIN)
        dist.all_reduce(_tmax, op=dist.ReduceOp.MAX)
        avg_k_info = (
            f"    Avg k: {_t[0].item() / _t[1].item():.2f} "
            f"(min: {int(_tmin[0].item())}, max: {int(_tmax[0].item())})\n"
        )

    avg_loss = 0
    if rank == 0:
        avg_loss = {k: v / num_batches for k, v in epoch_loss_meters.items()}
        logger1.info(
            f"--- Train Epoch: [{E}] ---\n"
            f"    Avg Loss: {avg_loss['total_loss']:.4f}\n"
            f"{avg_k_info}"
            f"    LR: {optimizer.param_groups[0]['lr']}\n"
            f"    Train time: {elapsed:.3f}"
        )
    return avg_loss


def _mb_apply_separate(memory_bank, res, logits, all_id_pair, cfg):
    """Inject the separate memory-bank bias into unbiased pair logits.

    Order matters: the bias is computed from the statistics of the *previous*
    batches, then the current batch is accumulated.  Otherwise a sample would
    vote for its own pseudo-label class.
    """
    per_layer_p = res.get("per_layer_patches")
    attr_sc = res.get("per_layer_attr_scores")
    obj_sc = res.get("per_layer_obj_scores")
    if per_layer_p is None or attr_sc is None or obj_sc is None:
        return logits

    device = per_layer_p.device
    D = per_layer_p.shape[-1]
    K = min(int(cfg.get("memory_bank_topk", 10)), attr_sc.shape[-1])
    query_first = cfg.get("memory_bank_query_before_update", True)

    pair_pred = logits.argmax(dim=-1).detach()
    all_id_pair = all_id_pair.to(device=device, dtype=torch.long)

    def _topk_patches(sc):
        _, idx = sc.topk(K, dim=-1)                       # [B, L, K]
        idx = idx.unsqueeze(-1).expand(-1, -1, -1, D)
        return per_layer_p.gather(2, idx)                 # [B, L, K, D]

    attr_p = _topk_patches(attr_sc)
    obj_p = _topk_patches(obj_sc)

    if query_first:
        biases = memory_bank.compute_logit_biases(
            attr_p, obj_p, all_id_pair,
            alpha=cfg.get("memory_bank_alpha", 1.0),
        )
        logits = logits + biases.to(logits.dtype)
        memory_bank.update_batch(
            attr_p, obj_p,
            all_id_pair[pair_pred, 0], all_id_pair[pair_pred, 1],
        )
    else:
        memory_bank.update_batch(
            attr_p, obj_p,
            all_id_pair[pair_pred, 0], all_id_pair[pair_pred, 1],
        )
        biases = memory_bank.compute_logit_biases(
            attr_p, obj_p, all_id_pair,
            alpha=cfg.get("memory_bank_alpha", 1.0),
        )
        logits = logits + biases.to(logits.dtype)
    return logits


def evaluate(
    model,
    evaluator,
    data_loader,
    rank,
    cfg,
    epoch_label="val",
    all_id_pair=None,
):
    model.eval()

    # ---- Memory bank (separate attr / obj) ---------------------------------
    # Built online during evaluation from the model's own unbiased argmax.
    use_mb = (
        cfg.get("use_memory_bank", False)
        and cfg.get("model_name", "") == "core"
        and all_id_pair is not None
    )
    memory_bank = None
    if use_mb:
        from model.memory_bank import PatchMemoryBank

        n_attrs = int(all_id_pair[:, 0].max().item()) + 1
        n_objs = int(all_id_pair[:, 1].max().item()) + 1
        bank_kwargs = dict(
            dim=cfg.dim,
            n_layers=len(cfg.layer_indices),
            n_attrs=n_attrs,
            n_objs=n_objs,
            epsilon=cfg.get("memory_bank_epsilon", 0.01),
            topk=cfg.get("memory_bank_topk", 10),
            layer_indices=list(cfg.layer_indices),
            refresh_every=cfg.get("memory_bank_refresh_every", 1),
        )
        memory_bank = PatchMemoryBank(**bank_kwargs)

        bank_ckpt = cfg.get("memory_bank_ckpt", "")
        if bank_ckpt and os.path.exists(bank_ckpt):
            memory_bank.load_state_dict(torch.load(bank_ckpt, map_location="cpu"))
            if rank == 0:
                logger2.info(f"Memory bank loaded from {bank_ckpt}")
                logger2.info(memory_bank.summary())
        else:
            if rank == 0:
                logger2.info("Memory bank: online accumulation (cold start)")

        if rank == 0:
            logger2.info(
                f"Memory bank config: alpha={cfg.get('memory_bank_alpha', 1.0)} "
                f"topk={bank_kwargs['topk']} "
                f"query_before_update="
                f"{cfg.get('memory_bank_query_before_update', True)} "
                f"sync_ranks={cfg.get('memory_bank_sync_ranks', False)}"
            )

    num_batches = len(data_loader)
    if rank == 0:
        all_logits = []
        all_logits_a = []
        all_logits_o = []
        all_logits_c_head = []
        all_logits_pair = []
        all_gt = {
            "a_label": [],
            "o_label": [],
            "c_label": [],
        }
        last_batch = None
        last_res = None

    logger2.start_timer(rank, "eval time")
    for i, batch in enumerate(data_loader):
        logger2.start_timer(rank, "batch time")
        with torch.no_grad():
            res = model(batch, return_mb_data=True) if use_mb else model(batch)
            if rank == 0:
                last_batch = batch
                last_res = res
            logits_dict = evaluator.final_logits(res)
            logits = logits_dict["pair"]
            if use_mb:
                logits = _mb_apply_separate(
                    memory_bank, res, logits, all_id_pair, cfg
                )
                sync_every = int(cfg.get("memory_bank_sync_every", 10))
                if (cfg.get("memory_bank_sync_ranks", False)
                        and (i + 1) % max(1, sync_every) == 0):
                    memory_bank.sync_stats()
            logits_a = logits_dict["attr"]
            logits_o = logits_dict["obj"]
            logits_c_head = logits_dict["comp_head"]
            logits_pair = logits_dict.get("pair_cls")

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
            logits_a_pad = pad_tensor(logits_a)
            logits_o_pad = pad_tensor(logits_o)
            logits_c_head_pad = pad_tensor(logits_c_head)
            attr_pad = pad_tensor(batch["attr_label"]).to(logits.device)
            obj_pad = pad_tensor(batch["obj_label"]).to(logits.device)
            pair_pad = pad_tensor(batch["pair_label"]).to(logits.device)

            gathered_logits = [
                torch.zeros_like(logits_pad)
                for _ in range(dist.get_world_size())
            ]
            gathered_logits_a = [
                torch.zeros_like(logits_a_pad)
                for _ in range(dist.get_world_size())
            ]
            gathered_logits_o = [
                torch.zeros_like(logits_o_pad)
                for _ in range(dist.get_world_size())
            ]
            gathered_logits_c_head = [
                torch.zeros_like(logits_c_head_pad)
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
            dist.all_gather(gathered_logits_a, logits_a_pad)
            dist.all_gather(gathered_logits_o, logits_o_pad)
            dist.all_gather(gathered_logits_c_head, logits_c_head_pad)
            dist.all_gather(gathered_attr, attr_pad)
            dist.all_gather(gathered_obj, obj_pad)
            dist.all_gather(gathered_pair, pair_pad)

            # logits_pair (CLS zero-shot) may be None if img_cls not in model output
            if logits_pair is not None:
                logits_pair_pad = pad_tensor(logits_pair)
                gathered_logits_pair = [
                    torch.zeros_like(logits_pair_pad)
                    for _ in range(dist.get_world_size())
                ]
                dist.all_gather(gathered_logits_pair, logits_pair_pad)

            # remove padding
            if rank == 0:
                logits_list = []
                logits_a_list = []
                logits_o_list = []
                logits_c_head_list = []
                logits_pair_list = []
                attr_list = []
                obj_list = []
                pair_list = []

                for j in range(dist.get_world_size()):
                    bs = gathered_bs[j]

                    logits_list.append(gathered_logits[j][:bs])
                    logits_a_list.append(gathered_logits_a[j][:bs])
                    logits_o_list.append(gathered_logits_o[j][:bs])
                    logits_c_head_list.append(gathered_logits_c_head[j][:bs])
                    if logits_pair is not None:
                        logits_pair_list.append(gathered_logits_pair[j][:bs])
                    attr_list.append(gathered_attr[j][:bs])
                    obj_list.append(gathered_obj[j][:bs])
                    pair_list.append(gathered_pair[j][:bs])

                all_logits.append(torch.cat(logits_list))
                all_logits_a.append(torch.cat(logits_a_list))
                all_logits_o.append(torch.cat(logits_o_list))
                all_logits_c_head.append(torch.cat(logits_c_head_list))
                if logits_pair is not None and logits_pair_list:
                    all_logits_pair.append(torch.cat(logits_pair_list))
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
        all_logits_a = torch.cat(all_logits_a, dim=0)
        all_logits_o = torch.cat(all_logits_o, dim=0)
        all_logits_c_head = torch.cat(all_logits_c_head, dim=0)
        all_logits_pair = torch.cat(all_logits_pair, dim=0) if all_logits_pair else None
        all_gt["a_label"] = torch.cat(all_gt["a_label"]).to(all_logits.device)
        all_gt["o_label"] = torch.cat(all_gt["o_label"]).to(all_logits.device)
        all_gt["c_label"] = torch.cat(all_gt["c_label"]).to(all_logits.device)

        stats = evaluator(all_logits, all_gt, all_logits_a, all_logits_o,
                          all_logits_c_head, all_logits_pair)
        logger2.info(
            f"--- Evaluation ---\n"
            f"    Eval time: {elapsed:.3f}\n"
            f"    AUC: {stats['AUC']:.4f}\n"
            f"    HM: {stats['HM']:.4f}\n"
            f"    Seen: {stats['Seen']:.4f}\n"
            f"    Unseen: {stats['Unseen']:.4f}\n"
            f"    Attr Acc: {stats['a_acc']:.4f}\n"
            f"    Obj Acc: {stats['o_acc']:.4f}\n"
            f"    Attr Head Acc: {stats['a_head_acc']:.4f}\n"
            f"    Obj Head Acc: {stats['o_head_acc']:.4f}\n"
            f"    Comp Head Acc: {stats['c_head_acc']:.4f}\n"
            f"    CLS Head Acc:  {stats.get('cls_head_acc', float('nan')):.4f}"
        )
        if use_mb:
            logger2.info(memory_bank.summary())

        # --- SparsePatchSelector 可视化：最后一个样本 ---
        if last_batch is not None and last_res is not None:
            patch_masks = last_res.get("patch_masks", None)
            if patch_masks is not None:
                # 取最后一个样本
                image_tensor = last_batch["image"][-1]            # [3, 224, 224]
                mask = patch_masks[-1].cpu()                      # [rounds, 294]
                attr_id = last_batch["attr_label"][-1].item()
                obj_id  = last_batch["obj_label"][-1].item()
                vocab = evaluator.data.vocab
                attr_str = vocab["attr"]["id2str"][attr_id]
                obj_str  = vocab["obj"]["id2str"][obj_id]
                save_path = os.path.join(
                    get_viz_path(cfg.output_dir, "vis_sparse_patches"),
                    f"{datetime.now().strftime('%Y%m%d_%H%M')}_{epoch_label}.png",
                )
                # Stage 1 (ratio=1.0) 时 mask 全选无信息量，score 热力图是关键
                r0_scores = last_res.get("selector_scores", None)
                if r0_scores is not None:
                    r0_scores = r0_scores[-1].cpu()  # [N] 最后一个样本

                # --- attr attention 权重 ---
                attn_a = last_res.get("attn_a", None)
                attn_weights = None
                if attn_a is not None:
                    # [B, n_heads, 1, k] → mean heads → [B, 1, k] → [k]
                    attn_weights = attn_a[-1].mean(dim=0).squeeze().cpu().float().numpy()

                visualize_sparse_patches(
                    image_tensor, mask, cfg.layer_indices,
                    attr_str, obj_str, save_path,
                    selector_scores=r0_scores,
                    attn_weights=attn_weights,
                )
                logger2.info(f"Sparse patch visualization saved to {save_path}")
    else:
        stats = None
    return stats


def stage1_evaluate(
    model,
    evaluator,
    data_loader,
    rank,
    cfg,
    epoch_label="s1",
    train_loader=None,
):
    """Stage 1 lightweight evaluation: only compute o_head_acc.

    Skips the full CZSL metric pipeline (AUC, HM, Seen, Unseen, etc.)
    since attribute and composition heads are frozen/untrained in Stage 1.
    Still generates sparse patch visualizations.

    Args:
        train_loader: optional train DataLoader.  If provided, one train
            sample is drawn and visualized alongside the val sample.
    """
    model.eval()
    num_batches = len(data_loader)

    if rank == 0:
        all_logits_o = []
        all_obj_labels = []
        last_batch = None
        last_res = None

    logger2.start_timer(rank, "eval time")
    for i, batch in enumerate(data_loader):
        logger2.start_timer(rank, "batch time")
        with torch.no_grad():
            res = model(batch)
            if rank == 0:
                last_batch = batch
                last_res = res

            # Only compute object head logits
            output_v = res["output_v"]
            o_feat = output_v[:, 1, :]  # [B, C]
            t_o = evaluator.vocab_t_o   # [K_o, C]
            logits_o = vocab_logits(o_feat, t_o, cfg.temperature)

            obj_label = batch["obj_label"]

            # Gather across GPUs
            local_bs = logits_o.shape[0]
            bs_tensor = torch.tensor([local_bs], device=logits_o.device, dtype=torch.long)
            gathered_bs = [torch.zeros_like(bs_tensor) for _ in range(dist.get_world_size())]
            dist.all_gather(gathered_bs, bs_tensor)
            gathered_bs = [x.item() for x in gathered_bs]
            max_bs = max(gathered_bs)

            def pad_tensor(x):
                if x.shape[0] == max_bs:
                    return x
                pad_shape = (max_bs - x.shape[0], *x.shape[1:])
                return torch.cat([x, torch.zeros(pad_shape, dtype=x.dtype, device=x.device)], dim=0)

            logits_o_pad = pad_tensor(logits_o)
            obj_pad = pad_tensor(obj_label).to(logits_o.device)

            gathered_logits_o = [torch.zeros_like(logits_o_pad) for _ in range(dist.get_world_size())]
            gathered_obj = [torch.zeros_like(obj_pad) for _ in range(dist.get_world_size())]
            dist.all_gather(gathered_logits_o, logits_o_pad)
            dist.all_gather(gathered_obj, obj_pad)

            if rank == 0:
                for j in range(dist.get_world_size()):
                    bs = gathered_bs[j]
                    all_logits_o.append(gathered_logits_o[j][:bs])
                    all_obj_labels.append(gathered_obj[j][:bs])

        elapsed = logger2.stop_timer(rank, "batch time")
        if rank == 0:
            if i % cfg.print_freq == 0 or i == num_batches - 1:
                logger2.info(f"[{i}/{num_batches - 1}] batch time: {elapsed:.3f}s")

    elapsed = logger2.stop_timer(rank, "eval time")

    # --- Train 样本采集（所有 rank 参与，DistributedSampler 要求） ---
    train_batch = None
    train_res = None
    if train_loader is not None:
        try:
            train_batch = next(iter(train_loader))
        except StopIteration:
            pass
        if train_batch is not None:
            with torch.no_grad():
                train_res = model(train_batch)

    if rank == 0:
        all_logits_o = torch.cat(all_logits_o, dim=0)
        all_obj_labels = torch.cat(all_obj_labels, dim=0).to(all_logits_o.device)
        o_head_acc = float(torch.mean(
            (all_logits_o.argmax(dim=-1) == all_obj_labels).float()
        ))

        stats = {"o_head_acc": o_head_acc}
        logger2.info(
            f"--- Stage 1 Evaluation ---\n"
            f"    Eval time: {elapsed:.3f}\n"
            f"    Obj Head Acc: {stats['o_head_acc']:.4f}"
        )

        # --- SparsePatchSelector 可视化（train + val 双样本） ---
        if last_batch is not None and last_res is not None:
            r0_scores = last_res.get("selector_scores", None)
            if r0_scores is not None:
                # --- Val 样本数据 ---
                val_image = last_batch["image"][-1]
                val_scores = r0_scores[-1].cpu()
                attr_id = last_batch["attr_label"][-1].item()
                obj_id = last_batch["obj_label"][-1].item()
                vocab = evaluator.data.vocab
                val_attr = vocab["attr"]["id2str"][attr_id]
                val_obj = vocab["obj"]["id2str"][obj_id]
                save_path = os.path.join(
                    get_viz_path(cfg.output_dir, "vis_sparse_patches"),
                    f"{datetime.now().strftime('%Y%m%d_%H%M')}_{epoch_label}.png",
                )

                # --- Val attr attention 权重 ---
                val_attn_a = last_res.get("attn_a", None)
                val_attn_weights = None
                if val_attn_a is not None:
                    val_attn_weights = val_attn_a[-1].mean(dim=0).squeeze().cpu().float().numpy()

                # --- Train 样本数据（已在所有 rank 上前向过） ---
                train_kw = {}
                if train_batch is not None and train_res is not None:
                    t_scores = train_res.get("selector_scores")
                    if t_scores is not None:
                        train_img = train_batch["image"][-1]
                        t_scores = t_scores[-1].cpu()
                        t_a_id = train_batch["attr_label"][-1].item()
                        t_o_id = train_batch["obj_label"][-1].item()
                        train_kw = {
                            "train_image_tensor": train_img,
                            "train_selector_scores": t_scores,
                            "train_attr_str": vocab["attr"]["id2str"][t_a_id],
                            "train_obj_str": vocab["obj"]["id2str"][t_o_id],
                        }
                        # --- Train attr attention 权重 ---
                        t_attn_a = train_res.get("attn_a")
                        if t_attn_a is not None:
                            t_attn_w = t_attn_a[-1].mean(dim=0).squeeze().cpu().float().numpy()
                            train_kw["train_attn_weights"] = t_attn_w

                visualize_sparse_patches(
                    val_image, None, cfg.layer_indices,
                    val_attr, val_obj, save_path,
                    selector_scores=val_scores,
                    attn_weights=val_attn_weights,
                    **train_kw,
                )
                logger2.info(f"Sparse patch visualization saved to {save_path}")
    else:
        stats = None
    return stats
