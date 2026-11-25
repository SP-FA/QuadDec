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
    memory_bank=None,
    train_id_pair=None,
):
    model.train()
    criterion.train()
    if hasattr(model, "set_epoch"):
        model.set_epoch(E)

    # 训练期记忆库：用 GT 标签在线累积，并把 unit-scale 偏置加回 pair logits。
    # bias 在 no_grad 下计算，梯度只经 ``loss_comp`` 回传到模型自己的 logits，
    # 因此是「bank 与网络协同」而不是让 bank 参数可微。
    use_bank = memory_bank is not None and train_id_pair is not None
    apply_bank_bias = bool(cfg.get("_apply_bank_bias", True))
    bank_alpha = float(cfg.get("memory_bank_train_alpha", 0.05))
    bank_alpha_a = cfg.get("memory_bank_train_alpha_attr")
    bank_alpha_o = cfg.get("memory_bank_train_alpha_obj")
    if bank_alpha_a is not None:
        bank_alpha_a = float(bank_alpha_a)
    if bank_alpha_o is not None:
        bank_alpha_o = float(bank_alpha_o)
    bank_warmup = max(0, int(cfg.get("memory_bank_train_warmup", 0)))
    bank_sync_every = max(1, int(cfg.get("memory_bank_train_sync_every", 50)))
    use_attr_obj = (bank_alpha_a is not None) and (bank_alpha_o is not None)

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
            res = model(batch, return_mb_data=True) if use_bank else model(batch)
            if use_bank:
                # 先查旧库得到本 batch 的偏置，再把本 batch 用 GT 累积进库
                result = _mb_compute_bias(
                    memory_bank, res, None, train_id_pair, cfg,
                    gt_labels=(batch["attr_label"], batch["obj_label"]),
                    update=True,
                    return_attr_obj=use_attr_obj,
                )
                bias_mb = result[0]
                bias_a = result[2] if use_attr_obj else None
                bias_o = result[4] if use_attr_obj else None
                if apply_bank_bias and (bank_warmup <= 0 or (E * num_batches + i + 1) > bank_warmup):
                    res["mb_bias"] = bias_mb
                    if bias_a is not None:
                        res["mb_bias_a"] = bias_a
                    if bias_o is not None:
                        res["mb_bias_o"] = bias_o
                # else: warmup — 只累积统计量，不施加偏置
            loss_dict = criterion(res, batch, model)
        t_fwd = time.perf_counter()

        if use_bank and (i + 1) % bank_sync_every == 0:
            # 跨卡同步充分统计量（增量式，不会重复计数）
            memory_bank.sync_stats()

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


def _mb_layer_weights(scores, mask=None):
    """Per-layer attention mass, normalised across layers (S17).

    The bank scores every selected layer with equal weight, but the model's
    own attention is concentrated on a couple of layers (``layer_foc`` in the
    logs is ~[0,...,0,0.07,0.93,0]).  Weighting each layer by the attention
    mass of its patches keeps the useful layers and mutes the rest.

    Args:
        scores: [B, L, n]  per-layer patch scores (higher = more relevant).
        mask:   [B, L, n] or None.  If given, only masked patches contribute
                (attention outside the key mask is exactly zero anyway).

    Returns:
        [B, L] float32, non-negative, rows summing to 1 (uniform if all zero).
    """
    if mask is not None:
        scores = scores * mask.to(scores.dtype)
    scores = scores.float()
    mass = scores.clamp_min(0.0).sum(dim=-1)          # [B, L]
    total = mass.sum(dim=-1, keepdim=True)
    w = mass / total.clamp_min(1e-6)
    degenerate = total.squeeze(-1) <= 1e-6
    if bool(degenerate.any()):
        uniform = torch.full_like(w, 1.0 / max(1, w.shape[-1]))
        w = torch.where(degenerate.unsqueeze(-1), uniform, w)
    return w


def _mb_patch_weights(scores):
    """Normalised per-patch weights inside each layer (S18).

    ``_class_scores`` used to take a plain mean over the K selected patches,
    treating the top-1 and the top-K patch as equally informative.  The
    attention scores are already a relevance measure, so use them directly.

    Args:
        scores: [B, L, K]
    Returns:
        [B, L, K] float32, rows summing to 1 (uniform if all zero).
    """
    w = scores.float().clamp_min(0.0)
    total = w.sum(dim=-1, keepdim=True)
    w = w / total.clamp_min(1e-6)
    degenerate = total.squeeze(-1) <= 1e-6
    if bool(degenerate.any()):
        uniform = torch.full_like(w, 1.0 / max(1, w.shape[-1]))
        w = torch.where(degenerate.unsqueeze(-1), uniform, w)
    return w


def _mb_compute_bias(memory_bank, res, logits, all_id_pair, cfg, logits_heads=None,
                     gt_labels=None, update=True, return_attr_obj=False):
    """Compute the separate memory-bank bias for the pair logits.

    Order matters: the bias is computed from the statistics of the *previous*
    batches, then the current batch is accumulated (``query_before_update``),
    so a sample never votes for its own label.

    Args:
        gt_labels: optional ``(attr_label, obj_label)``.  When given, the bank
            is accumulated with the **ground-truth** labels instead of the
            model's pseudo-labels (training-time bank).
        update: if False, only query the bank and leave its statistics intact
            (evaluation against a bank built during training).
        return_attr_obj: if True, also compute per-class attr/obj biases and
            return them as positions 2-5 of the result tuple.

    Returns:
        Always a 6-tuple ``(bias, pair_valid, bias_a, valid_a, bias_o, valid_o)``.
        Positions 2-5 are ``None`` when ``return_attr_obj`` is False or the
        model did not export per-layer data.
    """
    per_layer_p = res.get("per_layer_patches")
    attr_sc = res.get("per_layer_attr_scores")
    obj_sc = res.get("per_layer_obj_scores")
    if per_layer_p is None or attr_sc is None or obj_sc is None:
        return None, None, None, None, None, None

    device = per_layer_p.device
    B, L, Np, D = per_layer_p.shape
    K = min(int(cfg.get("memory_bank_topk", 10)), Np)
    query_first = cfg.get("memory_bank_query_before_update", True)
    use_layer_w = bool(cfg.get("memory_bank_layer_weight", True))
    use_patch_w = bool(cfg.get("memory_bank_patch_weight", True))

    # 稀疏 mask：mask 外 patch 不得进入 top-K。
    # 用 -inf 屏蔽 → topk(K) 对每个样本自动取 min(K, n_valid_sample) 个。
    # mask 内不足 K 的样本，多余位 score=-inf，S18 patch_weight 给 0 权重。
    # patch_masks [B, 1, L*Np] → [B, L, Np] bool
    sel_mask = res.get("patch_masks")
    if sel_mask is not None:
        sel_mask = sel_mask.view(B, L, Np).bool().to(device=device)

    all_id_pair = all_id_pair.to(device=device, dtype=torch.long)

    def _topk(sc):
        """Top-K (score, patch) pairs, restricted to mask-selected patches.

        Returns (scores, patches, valid_mask):
            scores:      [B, L, K]  dummy positions have -inf
            patches:     [B, L, K, D]  dummy positions are zeroed
            valid_mask:  [B, L, K] bool, False = dummy
        """
        if sel_mask is not None:
            sc = sc.masked_fill(~sel_mask, float("-inf"))
        w, idx = sc.topk(K, dim=-1)                        # [B, L, K]
        valid = w.isfinite()
        idx_e = idx.unsqueeze(-1).expand(-1, -1, -1, D)
        patches = per_layer_p.gather(2, idx_e)              # [B, L, K, D]
        # Zero out dummy patches so they don't affect bank sums
        patches = patches * valid.to(patches.dtype).unsqueeze(-1)
        return w, patches, valid

    attr_topw, attr_p, attr_vm = _topk(attr_sc)
    obj_topw, obj_p, obj_vm = _topk(obj_sc)

    attr_lw = _mb_layer_weights(attr_sc) if use_layer_w else None
    obj_lw = _mb_layer_weights(obj_sc) if use_layer_w else None
    attr_pw = _mb_patch_weights(attr_topw) if use_patch_w else None
    obj_pw = _mb_patch_weights(obj_topw) if use_patch_w else None

    # S14: pseudo-labels from the dedicated attribute / object heads when
    # available.  The pair argmax (acc ~0.27) is a strictly worse and more
    # biased label than ``a_head`` / ``o_head`` (acc 0.40 / 0.51), and the
    # bank is already split by attribute / object anyway.
    if gt_labels is not None:
        # 训练期：直接使用 GT，统计量干净，避免伪标签自我强化
        attr_pred = gt_labels[0].detach().to(device=device, dtype=torch.long)
        obj_pred = gt_labels[1].detach().to(device=device, dtype=torch.long)
    elif logits_heads is not None:
        attr_pred = logits_heads["attr"].argmax(dim=-1).detach()
        obj_pred = logits_heads["obj"].argmax(dim=-1).detach()
    else:
        pair_pred = logits.argmax(dim=-1).detach()
        attr_pred = all_id_pair[pair_pred, 0]
        obj_pred = all_id_pair[pair_pred, 1]

    def _update():
        memory_bank.update_batch(
            attr_p, obj_p, attr_pred, obj_pred,
            attr_mask=attr_vm, obj_mask=obj_vm,
        )

    def _bias():
        out = memory_bank.compute_logit_biases(
            attr_p, obj_p, all_id_pair,
            alpha=1.0,
            attr_layer_weights=attr_lw,
            obj_layer_weights=obj_lw,
            attr_patch_weights=attr_pw,
            obj_patch_weights=obj_pw,
            return_valid=True,
            return_attr_obj=return_attr_obj,
        )
        if return_attr_obj:
            biases, pair_valid, bias_a, valid_a, bias_o, valid_o = out
            return biases, pair_valid, bias_a, valid_a, bias_o, valid_o
        return out

    if not update:
        result = _bias()
    elif query_first:
        result = _bias()
        _update()
    else:
        _update()
        result = _bias()

    if return_attr_obj:
        biases, pair_valid, bias_a, valid_a, bias_o, valid_o = result
        biases = biases.to(logits.dtype) if logits is not None else biases
        return biases, pair_valid, bias_a, valid_a, bias_o, valid_o
    biases, pair_valid = result
    return biases.to(logits.dtype) if logits is not None else biases, pair_valid, None, None, None, None


def evaluate(
    model,
    evaluator,
    data_loader,
    rank,
    cfg,
    epoch_label="val",
    all_id_pair=None,
    external_bank=None,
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
    update_bank = True
    if use_mb and external_bank is not None:
        # 训练期在线构建的记忆库：eval 只查询，不再累积（避免与训练统计混用）
        memory_bank = external_bank
        update_bank = False
        if rank == 0:
            logger2.info("Memory bank: using training-time statistics (query only)")
            logger2.info(memory_bank.summary())
    elif use_mb:
        from model.memory_bank import PatchMemoryBank

        n_attrs = int(all_id_pair[:, 0].max().item()) + 1
        n_objs = int(all_id_pair[:, 1].max().item()) + 1
        bank_kwargs = dict(
            dim=cfg.dim,
            n_layers=len(cfg.layer_indices),
            n_attrs=n_attrs,
            n_objs=n_objs,
            epsilon=cfg.get("memory_bank_epsilon", 0.1),
            topk=cfg.get("memory_bank_topk", 10),
            layer_indices=list(cfg.layer_indices),
            refresh_every=cfg.get("memory_bank_refresh_every", 1),
            l2norm=cfg.get("memory_bank_l2norm", True),
            score_mode=cfg.get("memory_bank_score_mode", "loglik"),
            row_zscore=cfg.get("memory_bank_row_zscore", True),
        )
        memory_bank = PatchMemoryBank(**bank_kwargs)

        bank_ckpt = cfg.get("memory_bank_ckpt", "")
        if bank_ckpt and os.path.exists(bank_ckpt):
            memory_bank.load_state_dict(torch.load(bank_ckpt, map_location="cpu"))
            # 训练期构建的库只查询；旧的 ckpt 仍按在线累积行为
            if bool(cfg.get("memory_bank_train", False)):
                update_bank = False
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
                f"eps={bank_kwargs['epsilon']} "
                f"score_mode={bank_kwargs['score_mode']} "
                f"l2norm={bank_kwargs['l2norm']} "
                f"row_zscore={bank_kwargs['row_zscore']} "
                f"layer_weight={cfg.get('memory_bank_layer_weight', True)} "
                f"patch_weight={cfg.get('memory_bank_patch_weight', True)} "
                f"query_before_update="
                f"{cfg.get('memory_bank_query_before_update', True)} "
                f"sync_ranks={cfg.get('memory_bank_sync_ranks', True)}"
            )

    num_batches = len(data_loader)
    if rank == 0:
        all_logits = []
        all_bias_mb = []        # S2: unit-scale bank biases, evaluated separately
        all_valid_mb = []       # [B, P] which pairs the bank actually has stats for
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
        mb_bias_max = 0.0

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
            bias_mb = None
            if use_mb:
                # S2: keep the raw logits as the *primary* metric source and
                # evaluate the bank-biased logits as an independent second
                # readout.  The AUC machinery in the evaluator sweeps a single
                # scalar bias over all unseen pairs; feeding it per-pair bank
                # biases breaks the definition of that curve (P13), so the
                # bank must never touch ``all_logits``.
                bias_mb, pair_valid, _, _, _, _ = _mb_compute_bias(
                    memory_bank, res, logits, all_id_pair, cfg,
                    logits_heads=logits_dict,
                    update=update_bank,
                )
                if pair_valid is not None:
                    pair_valid = pair_valid.to(bias_mb.device)
                    pair_valid = pair_valid.unsqueeze(0).expand(
                        bias_mb.shape[0], -1).float()
                sync_every = int(cfg.get("memory_bank_sync_every", 10))
                if (update_bank and cfg.get("memory_bank_sync_ranks", True)
                        and (i + 1) % max(1, sync_every) == 0):
                    memory_bank.sync_stats()
                if rank == 0 and bias_mb is not None:
                    # 只用来看偏差量级，不参与任何指标（P1 诊断）。
                    mb_bias_max = max(mb_bias_max, float(bias_mb.abs().max()))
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

            # S2: bank biases are gathered alongside the raw logits so the
            # rank-0 evaluator can sweep alpha without another forward pass.
            if bias_mb is not None:
                bias_mb_pad = pad_tensor(bias_mb)
                valid_mb_pad = pad_tensor(pair_valid)
                gathered_bias_mb = [
                    torch.zeros_like(bias_mb_pad)
                    for _ in range(dist.get_world_size())
                ]
                gathered_valid_mb = [
                    torch.zeros_like(valid_mb_pad)
                    for _ in range(dist.get_world_size())
                ]
                dist.all_gather(gathered_bias_mb, bias_mb_pad)
                dist.all_gather(gathered_valid_mb, valid_mb_pad)

            # remove padding
            if rank == 0:
                logits_list = []
                logits_a_list = []
                logits_o_list = []
                logits_c_head_list = []
                logits_pair_list = []
                bias_mb_list = []
                valid_mb_list = []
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
                    if bias_mb is not None:
                        bias_mb_list.append(gathered_bias_mb[j][:bs])
                        valid_mb_list.append(gathered_valid_mb[j][:bs])
                    attr_list.append(gathered_attr[j][:bs])
                    obj_list.append(gathered_obj[j][:bs])
                    pair_list.append(gathered_pair[j][:bs])

                all_logits.append(torch.cat(logits_list))
                all_logits_a.append(torch.cat(logits_a_list))
                all_logits_o.append(torch.cat(logits_o_list))
                all_logits_c_head.append(torch.cat(logits_c_head_list))
                if logits_pair is not None and logits_pair_list:
                    all_logits_pair.append(torch.cat(logits_pair_list))
                if bias_mb is not None and bias_mb_list:
                    all_bias_mb.append(torch.cat(bias_mb_list))
                    all_valid_mb.append(torch.cat(valid_mb_list))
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
        if use_mb and all_bias_mb:
            # ---- S2 / S3: bank readout as a *parallel* metric ----------------
            # 主指标（AUC/Seen/Unseen/HM、以及 train.py 选 checkpoint 用的
            # 那些 key）始终来自未加偏置的 raw logits；bank 只在这里另算一份，
            # 并以 before → after → delta 的形式固定打印，用来判断 bank 到底
            # 帮了还是害了，而不是混进主表里污染对比。
            bias_mb = torch.cat(all_bias_mb, dim=0)
            valid_mb = torch.cat(all_valid_mb, dim=0).bool()

            # S3: 固定扫一遍 alpha。bias 是按行 z-score 的，alpha=1 意味着
            # “一个行内标准差”，对 logits（跨度约 1.4）来说通常仍偏大；
            # 扫一遍能直接看出是“力度问题”还是“方向问题”。
            alphas = list(cfg.get("memory_bank_alpha_sweep", [0.1, 0.3, 1.0]))
            primary_alpha = float(cfg.get("memory_bank_alpha", 1.0))
            if primary_alpha not in alphas:
                alphas.append(primary_alpha)

            rows = []
            stats_at = {}
            for a in alphas:
                s_mb = evaluator(
                    all_logits + a * bias_mb, all_gt,
                    all_logits_a, all_logits_o,
                    all_logits_c_head, all_logits_pair,
                )
                stats_at[a] = s_mb
                rows.append(
                    f"    {a:>6.2f}{s_mb['AUC']:>10.4f}{s_mb['Seen']:>10.4f}"
                    f"{s_mb['Unseen']:>10.4f}{s_mb['HM']:>10.4f}"
                )
            stats_mb = stats_at[primary_alpha]

            # S3 (诊断): bank 自己当分类器时到底对不对？
            # 只保留 close-world 且 bank 有统计量的 pair，与模型在同一子集上
            # 的 top-1 对比。如果 bank-only 明显低于模型，说明“方向问题”；
            # 如果接近或更高，说明只是融合权重没调好。
            close = evaluator.close_mask.unsqueeze(0).expand_as(valid_mb)
            allowed = valid_mb & close
            gt = all_gt["c_label"]
            gt_row = gt.view(-1, 1)
            covered = allowed.gather(1, gt_row).squeeze(1)
            bank_only = bias_mb.masked_fill(~allowed, -1e10).argmax(-1)
            model_only = all_logits.masked_fill(~close, -1e10).argmax(-1)
            n_cov = int(covered.sum())
            if n_cov > 0:
                bank_cov = float((bank_only[covered] == gt[covered]).float().mean())
                model_cov = float((model_only[covered] == gt[covered]).float().mean())
            else:
                bank_cov = model_cov = float("nan")
            bank_all = float((bank_only == gt).float().mean())
            model_all = float((model_only == gt).float().mean())

            def _delta(name):
                return stats_mb[name] - stats[name]

            logger2.info(
                f"--- Memory Bank (parallel readout) ---\n"
                f"    bias |max| (rank0, max over batches): {mb_bias_max:.4f}\n"
                f"    raw:   AUC {stats['AUC']:.4f}  Seen {stats['Seen']:.4f}  "
                f"Unseen {stats['Unseen']:.4f}  HM {stats['HM']:.4f}\n"
                f"    {'alpha':>6}{'AUC':>10}{'Seen':>10}{'Unseen':>10}{'HM':>10}\n"
                + "\n".join(rows) + "\n"
                f"    delta@alpha={primary_alpha:g}: AUC {_delta('AUC'):+.4f}  "
                f"Seen {_delta('Seen'):+.4f}  Unseen {_delta('Unseen'):+.4f}  "
                f"HM {_delta('HM'):+.4f}\n"
                f"    bank-only top1: all {bank_all:.4f} (model {model_all:.4f})  "
                f"covered {bank_cov:.4f} (model {model_cov:.4f}, n={n_cov}/{len(gt)})"
            )
            logger2.info(memory_bank.summary())
        elif use_mb:
            logger2.info(
                "Memory bank: model did not export per-layer patch data "
                "(return_mb_data) — bank readout skipped"
            )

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
