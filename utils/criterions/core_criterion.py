import torch
import torch.nn.functional as F
from utils.criterions.criterion import (
    SetCriterion,
    classification_loss,
    counterfactual_loss,
)
from utils.misc import vocab_logits


class CORECriterion(SetCriterion):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.lambda_diversity = cfg.get("lambda_mask_diversity", .05)
        self.use_counterfactual = cfg.get("use_counterfactual_loss", False)
        self.lambda_counterfactual = cfg.get("lambda_counterfactual", 0.1)
        self.current_stage = cfg.get("current_stage", "stage2")  # "stage1" | "stage2"
        self.stage1_epochs = cfg.get("stage1_epochs", 0)
        self.lambda_aux_obj = cfg.get("lambda_aux_obj", 0.1)

    def forward(self, res, batch, model):
        d = res["output_v"].device
        t_a, t_o, t_c = self._vocab_tensors(res)
        attr_label = batch["attr_label"].to(d)
        obj_label = batch["obj_label"].to(d)
        pair_label = batch["pair_label"].to(d)

        is_stage1 = self.current_stage == "stage1"

        # --- 分类损失（la/lc 在 Stage 1 中不参与 total_loss，仅 lo 有效） ---
        la, lo, lc = classification_loss(
            res["output_v"],
            t_a, t_o, t_c,
            attr_label, obj_label, pair_label,
            self.cfg.temperature,
        )

        # --- Bank consistency（训练期记忆库的偏置加在 pair logits 上）---
        # ``mb_bias`` 由 engine 用 GT 标签构建的 bank 在 no_grad 下算出，
        # 梯度只回传到模型自身 z_c；Stage 1 不使用 lc，跳过。
        mb_bias = res.get("mb_bias")
        fusion = self.cfg.get("memory_bank_train_fusion", "add")
        if mb_bias is not None and not is_stage1:
            z_c = res["output_v"][:, 2, :]
            if fusion == "gate":
                # logits *= (1 + scale·tanh(bias))：bank 通过 sigmoidal gate
                # 放大/抑制各类 logits，而非线性平移。gate=1 时无影响。
                gate_scale = self.cfg.get("memory_bank_gate_scale", 0.1)
                logits_c = vocab_logits(z_c, t_c, self.cfg.temperature)
                gate = 1.0 + gate_scale * torch.tanh(mb_bias)
                lc = F.cross_entropy(logits_c * gate, pair_label)
            else:  # "add"
                lc = F.cross_entropy(
                    vocab_logits(z_c, t_c, self.cfg.temperature) + mb_bias,
                    pair_label,
                )

        # --- 把 bank 偏置也扩展到 attr / obj 单类分类 ---
        # 使用与 pair logits 相同的融合方式（gate 或 add）。
        # 偏置是 no_grad 下算出的 unit-scale 值，梯度只回传到模型自身。
        # Stage 1 不使用 la/lo，跳过。
        mb_bias_a = res.get("mb_bias_a")
        if mb_bias_a is not None and not is_stage1:
            z_a = res["output_v"][:, 0, :]
            if fusion == "gate":
                gate_scale = self.cfg.get("memory_bank_gate_scale", 0.1)
                gate_a = 1.0 + gate_scale * torch.tanh(mb_bias_a)
                la = F.cross_entropy(
                    vocab_logits(z_a, t_a, self.cfg.temperature) * gate_a,
                    attr_label,
                )
            else:
                la = F.cross_entropy(
                    vocab_logits(z_a, t_a, self.cfg.temperature) + mb_bias_a,
                    attr_label,
                )

        mb_bias_o = res.get("mb_bias_o")
        if mb_bias_o is not None and not is_stage1:
            z_o = res["output_v"][:, 1, :]
            if fusion == "gate":
                gate_scale = self.cfg.get("memory_bank_gate_scale", 0.1)
                gate_o = 1.0 + gate_scale * torch.tanh(mb_bias_o)
                lo = F.cross_entropy(
                    vocab_logits(z_o, t_o, self.cfg.temperature) * gate_o,
                    obj_label,
                )
            else:
                lo = F.cross_entropy(
                    vocab_logits(z_o, t_o, self.cfg.temperature) + mb_bias_o,
                    obj_label,
                )

        # --- Auxiliary object loss（Stage 1 self-consistency on selected patches）---
        aux_lo = torch.zeros((), device=d)
        if is_stage1 and "aux_o" in res:
            aux_logits = vocab_logits(res["aux_o"], t_o, self.cfg.temperature)
            aux_lo = F.cross_entropy(aux_logits, obj_label)

        # --- mask diversity 损失（Stage 1 跳过，无 selector top-k 竞争） ---
        ld = torch.zeros((), device=d)
        if not is_stage1:
            soft_weights = res.get("soft_weights", None)
            if soft_weights is not None and soft_weights.shape[1] >= 2:
                sw_norm = torch.nn.functional.normalize(soft_weights, dim=-1)
                sim_matrix = sw_norm @ sw_norm.transpose(1, 2)
                ld = (
                    sim_matrix.sum((1, 2))
                    - sim_matrix.diagonal(dim1=1, dim2=2).sum(1)
                ).mean() / (soft_weights.shape[1] * (soft_weights.shape[1] - 1))
            else:
                masks = res["patch_masks"].float()
                if masks.shape[1] < 2 or self.cfg.get("sparse_patch_mode", "none") == "none":
                    ld = torch.zeros((), device=d)
                else:
                    normalized = masks / masks.sum(-1, keepdim=True).clamp_min(1.)
                    similarity = normalized @ normalized.transpose(1, 2)
                    ld = (similarity.sum((1, 2)) - similarity.diagonal(dim1=1, dim2=2).sum(1)).mean() / (masks.shape[1] * (masks.shape[1] - 1))

        # --- 反事实损失（Stage 1 跳过，cf forward 不存在）---
        l_cf = torch.zeros((), device=d)
        if not is_stage1 and self.use_counterfactual and "output_v_cf" in res:
            cf = res["output_v_cf"]
            l_cf = counterfactual_loss(cf[:, 0, :], self.cfg.temperature)

        if is_stage1:
            total = lo + self.lambda_aux_obj * aux_lo
        else:
            total = la + lo + lc + self.lambda_diversity * ld
            if self.use_counterfactual:
                total = total + self.lambda_counterfactual * l_cf

        return {
            "loss_attr": la if not is_stage1 else torch.zeros_like(la),
            "loss_obj": lo,
            "loss_comp": lc if not is_stage1 else torch.zeros_like(lc),
            "loss_diversity": ld,
            "loss_counterfactual": l_cf,
            "loss_aux_obj": aux_lo,
            "total_loss": total,
        }