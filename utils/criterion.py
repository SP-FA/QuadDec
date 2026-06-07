from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Literal, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.loss import CrossEntropyLoss

from utils import vocab_logits


# ---------------------------------------------------------------------------
# 一、正交性损失（可选）
# ---------------------------------------------------------------------------

def orthogonality_loss(
    x: torch.Tensor,
) -> torch.Tensor:
    """正交性损失 L_orth（可选）
    
    Args:
        components: [B, N, C]
    
    Returns:
        loss: [B]
    """
    B, N, C = x.shape
    v = F.normalize(x, p=2, dim=-1, eps=1e-8)
    gram = torch.bmm(v, v.transpose(1, 2))
    mask = 1 - torch.eye(N, device=x.device, dtype=x.dtype).expand(B, N, N)
    mask[:, 3:, 3:] = 0  # delta 内部区域 = 0，不约束正交
    return (gram * mask).pow(2).sum(dim=(1, 2)).mean()


# ---------------------------------------------------------------------------
# 二、语义保真损失
# ---------------------------------------------------------------------------

def reconstruction_loss(
    out: torch.tensor,
    target: torch.tensor,
) -> torch.Tensor:
    """重构损失

    Args:
        out: [B, N, C]
        target: [B, C]

    Returns:
        loss: [B]
    """
    out = F.normalize(out, dim=-1, eps=1e-8)
    return (out - target).pow(2).sum(dim=-1).mean()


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
def classification_loss(
    out: torch.Tensor,
    model: nn.Module,
    t_a, t_o, t_c: torch.Tensor,
    attr_label: torch.Tensor,
    obj_label: torch.Tensor,
    comp_label: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    """
    Full-vocabulary classification:

        logits = normalize(z) @ vocab_emb^T / temperature,

    then sum of three cross-entropy terms (attr / obj / comp)

    Args:
        out: [B, N, C]
        vocab_t_a: [Ka, C]
        vocab_t_o: [Ko, C]
        vocab_t_c: [Kp, C]
        obj_label, attr_label, comp_label: [B,] long, aligned with vocabulary id2str indices

    Returns:
        loss: scalar
    """
    a = out[:, 0, :]
    o = out[:, 1, :]
    epsilon = out[:, 2, :]
    
    all_delta = model(t_c, delta_only=True)
    delta_t = all_delta.mean(dim=0, keepdim=True)

    z_a = a + delta_t
    z_o = o + delta_t
    z_c = a + o + epsilon + delta_t

    ce = CrossEntropyLoss()
    l_a = ce(vocab_logits(z_a, t_a, temperature), attr_label)
    l_o = ce(vocab_logits(z_o, t_o, temperature), obj_label)
    l_c = ce(vocab_logits(z_c, t_c, temperature), comp_label)
    return l_a, l_o, l_c


# def denoising_loss(
#     z_a_dn, z_o_dn, z_c_dn: torch.Tensor,
#     t_a, t_o, t_c: torch.Tensor,
#     attr_label: torch.Tensor,
#     obj_label: torch.Tensor,
#     comp_label: torch.Tensor,
#     temperature: float = 0.07,
# ) -> torch.Tensor:
#     """Same as classification_loss on denoised heads (full vocabulary CE)."""
#     dn = torch.cat([z_a_dn, z_o_dn, z_c_dn], dim=1)
#     return classification_loss(
#         dn,
#         t_a, t_o, t_c,
#         attr_label,
#         obj_label,
#         comp_label,
#         temperature=temperature,
#     )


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
    l_ot = ot_transport_loss(T, cost)
    l_range = prototype_range_penalty(T)
    l_proj = l_ot + float(lambda_range) * l_range
    q = prototype_mass_fractions(T)
    return l_proj, l_ot, l_range, q


class SetCriterion(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

    def set_vocab_embeddings(self, vocab_embed: tuple[torch.tensor]):
        """Register full-vocabulary CLIP text embeddings (attr / obj / pair), built once before training"""
        t_a, t_o, t_c = vocab_embed
        self.register_buffer("cls_vocab_t_a", t_a, persistent=False)
        self.register_buffer("cls_vocab_t_o", t_o, persistent=False)
        self.register_buffer("cls_vocab_t_c", t_c, persistent=False)
    
    def loss(self, res, batch, out):
        loss_dict = {}
        total = out.new_zeros(())

        t_c = self.cls_vocab_t_c[batch["pair_label"]]

        if self.cfg.use_orth:
            l_orth = orthogonality_loss(out)
            loss_dict["loss_orth"] = l_orth
            total = total + self.cfg.lambda_orth * l_orth

        if self.cfg.use_recon:
            l_rec = reconstruction_loss(out, t_c)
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
            dev = out.device
            l_a, l_o, l_c = classification_loss(
                out,
                self.cls_vocab_t_a,
                self.cls_vocab_t_o,
                self.cls_vocab_t_c,
                batch["attr_label"].to(dev),
                batch["obj_label"].to(dev),
                batch["pair_label"].to(dev),
                temperature=self.cfg.temperature,
            )
            l_cls = l_a + l_o + l_c
            loss_dict["loss_attr"] = l_a
            loss_dict["loss_obj"] = l_o
            loss_dict["loss_comp"] = l_c
            loss_dict["loss_cls"] = l_cls
            total = total + self.cfg.lambda_cls * l_cls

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
        t_a = self.cls_vocab_t_a[batch["attr_label"]]
        t_o = self.cls_vocab_t_o[batch["obj_label"]]
        t_c = self.cls_vocab_t_c[batch["pair_label"]]

        total_loss_dict = {}
        if self.cfg.auxiliary_loss is False:
            out = res["output"]
            total_loss_dict = self.loss(res, batch, out)
        else:
            L = res["output"].shape[0]
            for i in range(L - 1):
                out = res["output"][i]
                loss_dict = self.loss(res, batch, out)
                for k, v in loss_dict.items():
                    total_loss_dict[f"aux_{i}_{k}"] = v
            out = res["output"][-1]
            loss_dict = self.loss(res, batch, out)
            total_loss_dict.update(loss_dict)

        if self.cfg.use_proj_ot:
            feat = res["feat"]
            proto = torch.stack([t_a, t_o, t_c], dim=1)  # [B, 3, C]
            l_proj, l_ot, l_range, ot_q = projection_ot_loss(
                feat,
                proto,
                eps=self.cfg.ot_eps,
                rho_row=self.cfg.ot_rho_row,
                rho_col=self.cfg.ot_rho_col,
                lambda_range=self.cfg.ot_lambda_range,
                sinkhorn_iter=self.cfg.ot_sinkhorn_iter,
            )
            total_loss_dict["loss_ot"] = l_ot
            total_loss_dict["loss_range"] = l_range
            total_loss_dict["loss_proj"] = l_proj
            # OT 列边际占比
            total_loss_dict["ot_attr_frac"] = ot_q[:, 0].mean()
            total_loss_dict["ot_obj_frac"] = ot_q[:, 1].mean()
            total_loss_dict["ot_comp_frac"] = ot_q[:, 2].mean()
            total_loss_dict["total_loss"] = total_loss_dict["total_loss"] + self.cfg.lambda_proj * l_proj
        else:
            if getattr(self, "cls_vocab_t_a", None) is None or self.cls_vocab_t_a.numel() == 0:
                raise RuntimeError(
                    "use_cls=True requires vocabulary CLIP embeddings: call "
                    "criterion.set_vocab_embeddings(...) once before the training loop "
                    "(see train.py)."
                )
            feat = res["feat"]
            dev = feat.device
            _, N, _ = feat.shape

            logits = vocab_logits(feat, self.cls_vocab_t_c, self.cfg.temperature)

            target = batch["pair_label"].to(dev)
            target = target.unsqueeze(1).expand(-1, N)

            l_proj = F.cross_entropy(
                logits.permute(0, 2, 1), 
                target, 
                reduction='none'
            )  # [B, N]
            l_proj = l_proj.sum(dim=1).mean()  # 每个样本内部 patch 求和，再 batch 平均
            
            total_loss_dict["loss_proj"] = l_proj
            total_loss_dict["total_loss"] = total_loss_dict["total_loss"] + self.cfg.lambda_proj * l_proj
        return total_loss_dict


def delta_loss(feature_batch, eps=1e-8):
    """
    Args:
        feature_batch: [B, C]，输入 delta_t 或 delta_v
        eps: 防止 log(0) 溢出
    Return:
        loss: 标量损失
    """
    B, _ = feature_batch.shape
    if B == 1:
        return torch.tensor(0.0, device=feature_batch.device)

    feat = F.normalize(feature_batch, p=2, dim=-1, eps=eps)
    center = feat.mean(dim=0, keepdim=True)
    center = F.normalize(center, p=2, dim=-1, eps=eps)
    cos_sim = (feat * center).sum(-1)
    loss = (1.0 - cos_sim).mean()
    return loss


class SetCriterion2(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

    def set_vocab_embeddings(self, vocab_embed) -> None:
        """Register full-vocabulary CLIP text embeddings (attr / obj / pair), built once before training"""
        t_a, t_o, t_c = vocab_embed
        self.register_buffer("vocab_t_a", t_a, persistent=False)
        self.register_buffer("vocab_t_o", t_o, persistent=False)
        self.register_buffer("vocab_t_c", t_c, persistent=False)
    
    def forward(self, res, batch, model):
        ####################### reconstruction loss #######################
        a_t = res["output_t"][:, 0, :]
        o_t = res["output_t"][:, 1, :]
        epsilon_t = res["output_t"][:, 2, :]
        delta_t = res["output_t"][:, 3, :]
        D = a_t.device

        t_a = self.vocab_t_a[batch["attr_label"]]
        t_o = self.vocab_t_o[batch["obj_label" ]]
        t_c = self.vocab_t_c[batch["pair_label"]]

        # print(f"a_t shape: {a_t.shape}, o_t shape: {o_t.shape}, epsilon_t shape: {epsilon_t.shape}, delta_t shape: {delta_t.shape}")
        # print(f"t_a shape: {t_a.shape}, t_o shape: {t_o.shape}, t_c shape: {t_c.shape}")

        loss_recon = reconstruction_loss(a_t + delta_t, t_a) \
                   + reconstruction_loss(o_t + delta_t, t_o) \
                   + reconstruction_loss(a_t + o_t + epsilon_t + delta_t, t_c)

        ####################### L2 loss  #######################
        a_v = res["output_v"][:, 0, :]
        o_v = res["output_v"][:, 1, :]
        epsilon_v = res["output_v"][:, 2, :]
        delta_v = res["output_v"][:, 3, :]

        loss_l2 = F.mse_loss(a_v, a_t) \
                + F.mse_loss(o_v, o_t) \
                + F.mse_loss(epsilon_v, epsilon_t)
        
        ####################### cls loss #######################
        attr_label = batch["attr_label"]
        obj_label = batch["obj_label"]
        pair_label = batch["pair_label"]
        
        l_a, l_o, l_c = classification_loss(
            res["output_v"],
            model,
            self.vocab_t_a,
            self.vocab_t_o,
            self.vocab_t_c,
            batch["attr_label"].to(D),
            batch["obj_label"].to(D),
            batch["pair_label"].to(D),
            temperature=self.cfg.temperature,
        )

        ####################### delta loss #######################
        loss_delta_t = delta_loss(delta_t)  
        loss_delta_v = delta_loss(delta_v)     

        return {
            "loss_recon": loss_recon,
            "loss_l2": loss_l2,
            "loss_attr": l_a,
            "loss_obj": l_o,
            "loss_comp": l_c,
            "loss_delta_t": loss_delta_t,
            "loss_delta_v": loss_delta_v,
            "total_loss": loss_recon + loss_l2 + (l_a + l_o + l_c) + (loss_delta_t + loss_delta_v),
        }
