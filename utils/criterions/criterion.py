from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.loss import CrossEntropyLoss

from utils import vocab_logits


# ---------------------------------------------------------------------------
# 三 / 四、分类与降噪
# ---------------------------------------------------------------------------
def classification_loss(
    out: torch.Tensor,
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
    z_a = a
    z_o = o
    # z_c = out[:, 2, :] if out.shape[1] == 3 else a + o + out[:, 2, :]
    z_c = out[:, 2, :]

    ce = CrossEntropyLoss()
    l_a = ce(vocab_logits(z_a, t_a, temperature), attr_label)
    l_o = ce(vocab_logits(z_o, t_o, temperature), obj_label)
    l_c = ce(vocab_logits(z_c, t_c, temperature), comp_label)
    return l_a, l_o, l_c


def primitive_consistency_loss(out, attr_label, obj_label):
    """Align primitive features across compositions that share a primitive.

    The loss intentionally does not penalize spatial-attention overlap.  It
    constrains attribute/object *representations* after conditional routing.
    """
    def _same_label_loss(features, labels):
        features = F.normalize(features, dim=-1, eps=1e-8)
        similarity = features @ features.t()
        same = labels[:, None].eq(labels[None, :])
        same.fill_diagonal_(False)
        if not same.any():
            return features.new_zeros(())
        return (1.0 - similarity[same]).mean()

    return _same_label_loss(out[:, 0], attr_label) + _same_label_loss(out[:, 1], obj_label)


def composition_cycle_loss(composition, attr_label, obj_label):
    """Apply a parallelogram constraint to observed 4-cycles in a batch.

    A cycle consists of (a1,o1), (a1,o2), (a2,o1), (a2,o2).  It is only
    evaluated when all four observed compositions occur in the current batch;
    otherwise it safely returns zero.  This makes the loss compatible with
    ordinary random mini-batches and distributed training.
    """
    grouped = {}
    for index, (attr, obj) in enumerate(zip(attr_label.tolist(), obj_label.tolist())):
        grouped.setdefault((attr, obj), []).append(index)

    attrs = sorted({attr for attr, _ in grouped})
    objs = sorted({obj for _, obj in grouped})
    losses = []
    for a_pos, attr_1 in enumerate(attrs):
        for attr_2 in attrs[a_pos + 1:]:
            for o_pos, obj_1 in enumerate(objs):
                for obj_2 in objs[o_pos + 1:]:
                    keys = ((attr_1, obj_1), (attr_1, obj_2), (attr_2, obj_1), (attr_2, obj_2))
                    if not all(key in grouped for key in keys):
                        continue
                    c11, c12, c21, c22 = [composition[grouped[key]].mean(dim=0) for key in keys]
                    losses.append(F.mse_loss(c11 + c22, c12 + c21))
    if not losses:
        return composition.new_zeros(())
    return torch.stack(losses).mean()


def counterfactual_loss(z: torch.Tensor, temperature: float = 0.07) -> torch.Tensor:
    """KL(softmax(z/τ) || Uniform) — push logits toward a uniform distribution.

    KL(p || u) = −H(p) + log(K),  where K is the number of classes.
    """
    log_probs = F.log_softmax(z / temperature, dim=-1)
    probs = F.softmax(z / temperature, dim=-1)
    K = z.shape[-1]
    entropy = -(probs * log_probs).sum(-1).mean()  # mean over batch
    return math.log(K) - entropy


def distribution_focal_loss(pred, target, gamma=2.0, reduction='mean'):
    """Distribution Focal Loss for soft-label regression.

    DFL(p, y) = −|y − p|^γ * (y·log(p) + (1−y)·log(1−p))

    Heavily penalises predictions far from the target while being tolerant
    of small errors.  Suitable for bbox overlap soft labels where the goal
    is to rank patches correctly rather than hit exact overlap values.

    Args:
        pred:  [*]  predicted probabilities in (0,1), typically sigmoid(logits).
        target: [*]  soft labels in [0,1].
        gamma: focusing parameter (default 2.0).
        reduction: 'mean' | 'none'.

    Returns:
        scalar loss (reduction='mean') or element-wise loss tensor.
    """
    pred = pred.clamp(1e-7, 1.0 - 1e-7)
    weight = (target - pred).abs().pow(gamma)
    bce = F.binary_cross_entropy(pred, target, reduction='none')
    loss = weight * bce
    return loss.mean() if reduction == 'mean' else loss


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

    def _vocab_tensors(self, res):
        """优先使用模型 forward 里按最新 prompt 重算的词表特征，回退到 buffer。

        prompt 模式下模型保证：训练 forward 返回的 ``vocab_t_c`` 按 train_id_pair
        行序（与 batch 的 pair_label 对齐），评估 forward 返回的按 all_id_pair
        行序；buffer 回退路径本身也按 train_pair 行序，因此这里无需再做索引映射。
        """
        return (
            res.get("vocab_t_a", self.vocab_t_a),
            res.get("vocab_t_o", self.vocab_t_o),
            res.get("vocab_t_c", self.vocab_t_c),
        )
    
    def forward(self, res, batch, model):
        if self.cfg.auxiliary_loss: raise NotImplementedError
        D = res["output_v"].device

        t_a, t_o, t_c = self._vocab_tensors(res)
        
        output = res["output_v"]
        composition = res.get("composition_feature")
        classification_output = output if composition is None else torch.cat(
            [output[:, :2], composition.unsqueeze(1)], dim=1
        )
        attr_label = batch["attr_label"].to(D)
        obj_label = batch["obj_label"].to(D)
        pair_label = batch["pair_label"].to(D)
        l_a, l_o, l_c = classification_loss(
            classification_output,
            t_a,
            t_o,
            t_c,
            attr_label,
            obj_label,
            pair_label,
            temperature=self.cfg.temperature,
        )

        l_primitive = output.new_zeros(())
        if self.cfg.get("use_primitive_consistency", False) and self.cfg.model_name == "cef":
            l_primitive = primitive_consistency_loss(output, attr_label, obj_label)

        l_cycle = output.new_zeros(())
        if self.cfg.get("use_composition_cycle", False) and composition is not None and self.cfg.model_name == "cef":
            l_cycle = composition_cycle_loss(composition, attr_label, obj_label)

        total = (
            self.cfg.get("attr_loss_weight", 1.0) * l_a +
            self.cfg.get("obj_loss_weight", 1.0) * l_o +
            l_c
        )
        total = total + self.cfg.get("lambda_primitive_consistency", 0.0) * l_primitive
        total = total + self.cfg.get("lambda_composition_cycle", 0.0) * l_cycle

        return {
            "loss_attr": l_a,
            "loss_obj": l_o,
            "loss_comp": l_c,
            "loss_primitive_consistency": l_primitive,
            "loss_composition_cycle": l_cycle,
            "total_loss": total,
        }
