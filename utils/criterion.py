from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Literal, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.loss import CrossEntropyLoss

from utils import vocab_logits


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
    
    # all_delta = model(t_c, delta_only=True)
    # delta_t = all_delta.mean(dim=0, keepdim=True)

    z_a = a  # + delta_t
    z_o = o  # + delta_t
    z_c = a + o + epsilon  # + delta_t

    ce = CrossEntropyLoss()
    l_a = ce(vocab_logits(z_a, t_a, temperature), attr_label)
    l_o = ce(vocab_logits(z_o, t_o, temperature), obj_label)
    l_c = ce(vocab_logits(z_c, t_c, temperature), comp_label)
    return l_a, l_o, l_c


class SetCriterion(nn.Module):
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
        if self.cfg.auxiliary_loss: raise NotImplementedError

        ####################### reconstruction loss #######################
        # a_t = res["output_t"][:, 0, :]
        # o_t = res["output_t"][:, 1, :]
        # epsilon_t = res["output_t"][:, 2, :]
        # delta_t = res["output_t"][:, 3, :]
        D = res["output_v"].device

        # t_a = self.vocab_t_a[batch["attr_label"]]
        # t_o = self.vocab_t_o[batch["obj_label" ]]
        # t_c = self.vocab_t_c[batch["pair_label"]]

        # loss_recon = reconstruction_loss(a_t + delta_t, t_a) \
        #            + reconstruction_loss(o_t + delta_t, t_o) \
        #            + reconstruction_loss(a_t + o_t + epsilon_t + delta_t, t_c)

        ####################### L2 loss  #######################
        # a_v = res["output_v"][:, 0, :]
        # o_v = res["output_v"][:, 1, :]
        # epsilon_v = res["output_v"][:, 2, :]
        # delta_v = res["output_v"][:, 3, :]

        # loss_l2 = F.mse_loss(a_v, a_t) \
        #         + F.mse_loss(o_v, o_t) \
        #         + F.mse_loss(epsilon_v, epsilon_t)
        
        ####################### cls loss #######################
        # attr_label = batch["attr_label"]
        # obj_label = batch["obj_label"]
        # pair_label = batch["pair_label"]
        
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

        return {
            # "loss_recon": loss_recon,
            # "loss_l2": loss_l2,
            "loss_attr": l_a,
            "loss_obj": l_o,
            "loss_comp": l_c,
            "total_loss": l_a + l_o + l_c,  # loss_recon + loss_l2 + (l_a + l_o + l_c),
        }
