from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Literal, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.loss import CrossEntropyLoss


# ---------------------------------------------------------------------------
# 一、正交性损失（可选）
# ---------------------------------------------------------------------------

def orthogonality_loss(
    x: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """正交性损失 L_orth（可选）
    
    Args:
        components: [B, N, C]
    
    Returns:
        loss: [B]
    """
    _, N, C = x.shape
    v = F.normalize(x, p=2, dim=-1, eps=eps)
    g = torch.bmm(v, v.transpose(1, 2))
    eye = torch.eye(N, device=g.device, dtype=g.dtype).unsqueeze(0).expand_as(g)
    return (g - eye).pow(2).sum(dim=(1, 2)).mean()


# ---------------------------------------------------------------------------
# 二、语义保真损失
# ---------------------------------------------------------------------------

def reconstruction_loss(
    z_a: torch.Tensor,
    z_o: torch.Tensor,
    z_c: torch.Tensor,
    t_c: torch.Tensor,
) -> torch.Tensor:
    """重构损失

    Args:
        z_a, z_o, z_c, t_ij: [B, C]

    Returns:
        loss: [B]
    """
    recon = z_o + z_a + z_c
    return (recon - t_c).pow(2).sum(dim=-1).mean()


def _var_within_group_mean_over_dims(z: torch.Tensor) -> torch.Tensor:
    """
    Args:
        z: [B, C]

    Returns:
        loss: [B]
    """
    if z.shape[0] <= 1:
        return z.new_zeros(())
    return z.var(dim=0, unbiased=False).mean()


def invariance_loss(
    z_a: torch.Tensor,
    z_o: torch.Tensor,
    obj_id: torch.Tensor,
    attr_id: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """不变性损失

    Args:
        z_a, z_o: [B, C]
        obj_id, attr_id: [B,]
    
    Returns:
        l_inv_o: [B]
        l_inv_a: [B]
    """
    l_inv_o = z_o.new_zeros(())
    objs = torch.unique(obj_id)
    if objs.numel() > 0:
        parts = []
        for oid in objs:
            m = obj_id == oid
            if m.sum() > 1:
                parts.append(_var_within_group_mean_over_dims(z_o[m]))
        if parts:
            l_inv_o = torch.stack(parts).mean()

    l_inv_a = z_a.new_zeros(())
    attrs = torch.unique(attr_id)
    if attrs.numel() > 0:
        parts = []
        for aid in attrs:
            m = attr_id == aid
            if m.sum() > 1:
                parts.append(_var_within_group_mean_over_dims(z_a[m]))
        if parts:
            l_inv_a = torch.stack(parts).mean()

    return l_inv_o, l_inv_a


# ---------------------------------------------------------------------------
# 三 / 四、分类与降噪
# ---------------------------------------------------------------------------

def _vocab_logits(
    z: torch.Tensor,
    vocab_emb: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """
    Args:
        z: [B,C]
        vocab_emb: [K,C] (CLIP text cls, L2-normalized)
        temperature
    """
    z_n = F.normalize(z.float(), dim=-1, eps=1e-8)
    w = vocab_emb.float()
    return (z_n @ w.t()) / float(temperature)


def classification_loss(
    z_a: torch.Tensor,
    z_o: torch.Tensor,
    z_c: torch.Tensor,
    t_a: torch.Tensor,
    t_o: torch.Tensor,
    t_c: torch.Tensor,
    obj_label: torch.Tensor,
    attr_label: torch.Tensor,
    comp_label: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    """
    Full-vocabulary classification:

        logits = normalize(z) @ vocab_emb^T / temperature,

    then sum of three cross-entropy terms (attr / obj / comp)

    Args:
        z_a, z_o, z_c: [B, C]
        vocab_t_a: [Ka, C]
        vocab_t_o: [Ko, C]
        vocab_t_c: [Kp, C]
        obj_label, attr_label, comp_label: [B,] long, aligned with vocabulary id2str indices

    Returns:
        loss: scalar
    """
    ce = CrossEntropyLoss()
    l_a = ce(_vocab_logits(z_a, t_a, temperature), attr_label)
    l_o = ce(_vocab_logits(z_o, t_o, temperature), obj_label)
    l_c = ce(_vocab_logits(z_c, t_c, temperature), comp_label)
    return l_a, l_o, l_c


def denoising_loss(
    z_a_dn: torch.Tensor,
    z_o_dn: torch.Tensor,
    z_c_dn: torch.Tensor,
    vocab_t_a: torch.Tensor,
    vocab_t_o: torch.Tensor,
    vocab_t_c: torch.Tensor,
    obj_label: torch.Tensor,
    attr_label: torch.Tensor,
    pair_label: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    """Same as classification_loss on denoised heads (full vocabulary CE)."""
    return classification_loss(
        z_a_dn,
        z_o_dn,
        z_c_dn,
        vocab_t_a,
        vocab_t_o,
        vocab_t_c,
        obj_label,
        attr_label,
        pair_label,
        temperature=temperature,
    )


# ---------------------------------------------------------------------------
# 五、最优传输（Unbalanced Sinkhorn）+ 范围惩罚
# ---------------------------------------------------------------------------

def cosine_cost(feat: torch.Tensor, proto: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Args:
        feat: [B, N, C]
        proto: [B, K, C]
        eps: float

    Returns:
        cost: [B, N, K]
    """
    fn = F.normalize(feat, p=2, dim=-1, eps=eps)
    pn = F.normalize(proto, p=2, dim=-1, eps=eps)
    pn = pn.transpose(1, 2)
    cos = torch.einsum("bnd,bdk->bnk", fn, pn)
    return (1.0 - cos).clamp(0.0, 2.0)


def sinkhorn_unbalanced(
    cost: torch.Tensor,
    mu: torch.Tensor,
    nu: torch.Tensor,
    eps: float,
    rho_row: float,
    rho_col: float,
    max_iter: int = 64,
    tol: float = 1e-6,
) -> torch.Tensor:
    """最优传输（Unbalanced Sinkhorn）

    Args:
        cost: [B, N, K]
        mu: [B, N]
        nu: [B, K]
        eps: float
        rho_row: float
        rho_col: float
        max_iter: int
        tol: float

    Returns:
        T: [B, N, K]
    """
    B, N, M = cost.shape
    device, dtype = cost.device, cost.dtype

    mu = mu.to(device=device, dtype=dtype).reshape(1, N).expand(B, N).contiguous()
    nu = nu.to(device=device, dtype=dtype).reshape(1, M).expand(B, M).contiguous()

    log_mu = torch.log(mu.clamp_min(1e-20))
    log_nu = torch.log(nu.clamp_min(1e-20))

    f_row = float(rho_row) / (float(rho_row) + float(eps))
    f_col = float(rho_col) / (float(rho_col) + float(eps))

    log_K = -cost / float(eps)
    log_K = log_K - log_K.amax(dim=(1, 2), keepdim=True)

    log_u = torch.zeros(B, N, device=device, dtype=dtype)
    log_v = torch.zeros(B, M, device=device, dtype=dtype)

    for _ in range(max_iter):
        log_u_prev = log_u
        log_kv = torch.logsumexp(log_K + log_v.unsqueeze(1), dim=2)
        log_u = f_row * (log_mu - log_kv)

        log_ktv = torch.logsumexp(log_K.transpose(1, 2) + log_u.unsqueeze(1), dim=2)
        log_v = f_col * (log_nu - log_ktv)

        if (log_u - log_u_prev).abs().max() < tol:
            break

    log_T = log_K + log_u.unsqueeze(-1) + log_v.unsqueeze(1)
    return torch.exp(log_T)


def ot_transport_loss(
    T: torch.Tensor,
    cost: torch.Tensor,
    temperature: int,
) -> torch.Tensor:
    """最优传输损失
    
    Args:
        T: [B, N, K]
        cost: [B, N, K]
        temperature

    Returns:
        loss: [B]
    """
    sim = 1.0 - cost
    logits = sim / 0.01
    log_probs = F.log_softmax(logits, dim=-1)
    T_detach = T.detach()
    return -(T_detach * log_probs).sum(dim=-1).mean()


def prototype_mass_fractions(T: torch.Tensor) -> torch.Tensor:
    """各目标（原型列）上的总传输质量占比

    Args:
        T: [B, N, K]

    Returns:
        q: [B, K]，每行对 K 个目标的比例和为 1
    """
    mass = T.sum(dim=1).clamp_min(1e-12)
    return mass / mass.sum(dim=1, keepdim=True).clamp_min(1e-12)


def prototype_range_penalty(
    T: torch.Tensor,
    low: float = 0.2,
    high: float = 0.6,
) -> torch.Tensor:
    """范围约束
    
    Args:
        T: [B, N, K]
        low: float
        high: float

    Returns:
        loss: [B]
    """
    q = prototype_mass_fractions(T)
    below = (low - q).clamp(min=0.0).pow(2)
    above = (q - high).clamp(min=0.0).pow(2)
    return (below + above).sum(dim=1).mean()


def projection_ot_loss(
    feat: torch.Tensor,
    proto: torch.Tensor,
    eps: float,
    rho_row: float,
    rho_col: float,
    lambda_range: float,
    temperature: int,
    sinkhorn_iter: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Args:
        feat: [B, N, C]
        proto: [B, K, C]
        eps: float
        rho_row: float
        rho_col: float
        lambda_range: float
        temperature: int
        sinkhorn_iter: int

    Returns:
        l_proj, l_ot, l_range: 标量损失
        q: [B, K] 各目标质量占比（与 range penalty 中一致），便于日志统计
    """
    _, N, C = feat.shape

    mu = torch.full((N,), 1.0 / N, device=feat.device, dtype=feat.dtype)
    nu = torch.full((3,), 1.0 / 3.0, device=feat.device, dtype=feat.dtype)
    
    cost = cosine_cost(feat, proto)
    T = sinkhorn_unbalanced(cost, mu, nu, eps, rho_row, rho_col, max_iter=sinkhorn_iter)
    l_ot = ot_transport_loss(T, cost, temperature)
    l_range = prototype_range_penalty(T)
    l_proj = l_ot + float(lambda_range) * l_range
    q = prototype_mass_fractions(T)
    return l_proj, l_ot, l_range, q


def split_quad_components(output: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Args:
        output: [B, K, C]

    Returns:
        z_a: [B, C]
        z_o: [B, C]
        z_c: [B, C]
    """
    z_a = output[:, 0, :]
    z_o = output[:, 1, :]
    z_c = output[:, 2, :]
    return z_a, z_o, z_c


class SetCriterion(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

    def set_cls_vocab_embeddings(
        self,
        vocab_t_a: torch.Tensor,
        vocab_t_o: torch.Tensor,
        vocab_t_c: torch.Tensor,
    ) -> None:
        """Register full-vocabulary CLIP text embeddings (attr / obj / pair), built once before training."""
        self.register_buffer("cls_vocab_t_a", vocab_t_a, persistent=False)
        self.register_buffer("cls_vocab_t_o", vocab_t_o, persistent=False)
        self.register_buffer("cls_vocab_t_c", vocab_t_c, persistent=False)
    
    def loss(self, res, batch, out):
        loss_dict = {}
        total = out.new_zeros(())
        z_a, z_o, z_c = split_quad_components(out)
        t_c = res["t_c"]

        if self.cfg.use_orth:
            l_orth = orthogonality_loss(out)
            loss_dict["loss_orth"] = l_orth
            total = total + self.cfg.lambda_orth * l_orth

        if self.cfg.use_recon:
            l_rec = reconstruction_loss(z_a, z_o, z_c, t_c)
            loss_dict["loss_recon"] = l_rec
            total = total + self.cfg.lambda_recon * l_rec

        # if self.cfg.use_invariance:
        #     l_inv_o, l_inv_a = invariance_loss(
        #         z_a, z_o, 
        #         batch["obj_id"], batch["attr_id"]
        #     )
        #     l_inv = l_inv_o + l_inv_a
        #     loss_dict["loss_inv_o"] = l_inv_o
        #     loss_dict["loss_inv_a"] = l_inv_a
        #     loss_dict["loss_invariance"] = l_inv
        #     total = total + self.cfg.lambda_invariance * l_inv

        if self.cfg.use_cls:
            dev = z_o.device
            l_a, l_o, l_c = classification_loss(
                z_a, z_o, z_c,
                res["t_a"].to(dev),
                res["t_o"].to(dev),
                res["t_c"].to(dev),
                batch["obj_label"].to(dev),
                batch["attr_label"].to(dev),
                batch["pair_label"].to(dev),
                temperature=self.cfg.temperature,
            )
            l_cls = l_a + l_o + l_c
            loss_dict["loss_attr"] = l_a
            loss_dict["loss_obj"] = l_o
            loss_dict["loss_comp"] = l_c
            loss_dict["loss_cls"] = l_cls
            total = total + self.cfg.lambda_cls * l_cls

            
            # if getattr(self, "cls_vocab_t_a", None) is None or self.cls_vocab_t_a.numel() == 0:
            #     raise RuntimeError(
            #         "use_cls=True requires vocabulary CLIP embeddings: call "
            #         "criterion.set_cls_vocab_embeddings(...) once before the training loop "
            #         "(see train.py)."
            #     )
            # dev = z_o.device
            # l_a, l_o, l_c = classification_loss(
            #     z_a, z_o, z_c,
            #     self.cls_vocab_t_a.to(dev),
            #     self.cls_vocab_t_o.to(dev),
            #     self.cls_vocab_t_c.to(dev),
            #     batch["obj_label"].to(dev),
            #     batch["attr_label"].to(dev),
            #     batch["pair_label"].to(dev),
            #     temperature=self.cfg.temperature,
            # )
            # l_cls = l_a + l_o + l_c
            # loss_dict["loss_attr"] = l_a
            # loss_dict["loss_obj"] = l_o
            # loss_dict["loss_comp"] = l_c
            # loss_dict["loss_cls"] = l_cls
            # total = total + self.cfg.lambda_cls * l_cls

        # if self.cfg.use_denoising:
        #     out_dn = res.get("output_dn")
        #     if out_dn is None:
        #         raise KeyError("use_denoising=True requires outputs['output_dn'].")
        #     z_a_d, z_o_d, z_c_d = split_quad_components(out_dn)
        #     l_dn = denoising_loss(
        #         z_a_d,
        #         z_o_d,
        #         z_c_d,
        #         self.cls_vocab_t_a,
        #         self.cls_vocab_t_o,
        #         self.cls_vocab_t_c,
        #         batch["obj_label"],
        #         batch["attr_label"],
        #         batch["pair_label"],
        #         temperature=self.cfg.temperature,
        #     )
        #     loss_dict["loss_denoising"] = l_dn
        #     total = total + self.cfg.lambda_dn * l_dn

        loss_dict["total_loss"] = total
        return loss_dict

    def forward(
        self,
        res: Dict[str, torch.Tensor],
        batch: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        total_loss_dict = {}
        if self.cfg.auxiliary_loss is False:
            out = res["output"]
            total_loss_dict = self.loss(res, batch, out)
        else:
            L = res["output"].shape[0]
            for i in range(len(L) - 1):
                out = res["output"][i]
                loss_dict = self.loss(res, batch, out)
                for k, v in loss_dict.items():
                    total_loss_dict[f"aux_{i}_{k}"] = v
            out = res["output"][-1]
            loss_dict = self.loss(res, batch, out)
            total_loss_dict.update(loss_dict)

        # if self.cfg.use_proj_ot:
        #     t_a = res["t_a"]
        #     t_o = res["t_o"]
        #     t_c = res["t_c"]
        #     feat = res["feat"]
        #     proto = torch.stack([t_a, t_o, t_c], dim=1)  # [B, 3, C]
        #     l_proj, l_ot, l_range, ot_q = projection_ot_loss(
        #         feat,
        #         proto,
        #         eps=self.cfg.ot_eps,
        #         rho_row=self.cfg.ot_rho_row,
        #         rho_col=self.cfg.ot_rho_col,
        #         lambda_range=self.cfg.ot_lambda_range,
        #         temperature=self.cfg.temperature,
        #         sinkhorn_iter=self.cfg.ot_sinkhorn_iter,
        #     )
        #     total_loss_dict["loss_ot"] = l_ot
        #     total_loss_dict["loss_range"] = l_range
        #     total_loss_dict["loss_proj"] = l_proj
        #     # OT 列边际占比
        #     total_loss_dict["ot_attr_frac"] = ot_q[:, 0].mean()
        #     total_loss_dict["ot_obj_frac"] = ot_q[:, 1].mean()
        #     total_loss_dict["ot_comp_frac"] = ot_q[:, 2].mean()
        #     total_loss_dict["total_loss"] = total_loss_dict["total_loss"] + self.cfg.lambda_proj * l_proj
        # else:
        #     if getattr(self, "cls_vocab_t_a", None) is None or self.cls_vocab_t_a.numel() == 0:
        #         raise RuntimeError(
        #             "use_cls=True requires vocabulary CLIP embeddings: call "
        #             "criterion.set_cls_vocab_embeddings(...) once before the training loop "
        #             "(see train.py)."
        #         )
        #     feat = res["feat"]
        #     dev = feat.device
        #     _, N, _ = feat.shape

        #     t_c = self.cls_vocab_t_c.to(dev)
        #     logits = _vocab_logits(feat, t_c, self.cfg.temperature)
        #     logits = logits.reshape(-1, logits.shape[-1])

        #     target = batch["pair_label"].to(dev)
        #     target = target.unsqueeze(1).expand(-1, N).reshape(-1)
        #     ce = CrossEntropyLoss()
        #     l_proj = ce(logits, target)
            
        #     total_loss_dict["loss_proj"] = l_proj
        #     total_loss_dict["total_loss"] = total_loss_dict["total_loss"] + self.cfg.lambda_proj * l_proj
        return total_loss_dict
