import torch
import torch.nn.functional as F

from utils.criterions.criterion import SetCriterion, classification_loss
from utils.misc import vocab_logits


class CORECriterion(SetCriterion):
    def __init__(self, cfg):
        super().__init__(cfg)
        # "stage1" | "stage2"；由 train.py 在构造后显式设置
        self.current_stage = "stage2"
        self.lambda_aux_obj = cfg.get("lambda_aux_obj", 0.1)
        # Logit-adjusted CE: set by train.py after computing class frequencies
        self.logit_adjustment: dict | None = None

    def set_logit_adjustment(self, freq_a, freq_o, freq_c, tau: float = 1.0):
        """Enable logit-adjusted CE with per-task class frequencies."""
        self.logit_adjustment = dict(
            tau=tau,
            freq_a=freq_a,
            freq_o=freq_o,
            freq_c=freq_c,
        )

    def forward(self, res, batch, model):
        d = res["output_v"].device
        t_a, t_o, t_c = self._vocab_tensors(res)
        attr_label = batch["attr_label"].to(d)
        obj_label = batch["obj_label"].to(d)
        pair_label = batch["pair_label"].to(d)

        is_stage1 = self.current_stage == "stage1"

        # Build per-task logit adjustment for this forward pass
        la_adj = None
        if self.logit_adjustment is not None:
            la_adj = dict(
                tau=self.logit_adjustment["tau"],
                freq=self.logit_adjustment["freq_a"],
            )

        # --- 分类损失（la/lc 在 Stage 1 中不参与 total_loss，仅 lo 有效） ---
        la, lo, lc = classification_loss(
            res["output_v"],
            t_a, t_o, t_c,
            attr_label, obj_label, pair_label,
            self.cfg.temperature,
            label_smoothing=self.cfg.get("label_smoothing", 0.0),
            logit_adjustment=la_adj,
        )
        # Apply logit adjustment to object loss separately
        if self.logit_adjustment is not None:
            lo_adj = dict(
                tau=self.logit_adjustment["tau"],
                freq=self.logit_adjustment["freq_o"],
            )
            # Recompute lo with adjustment by calling classification_loss
            # with only o-component enabled via a dedicated path.
            # Simpler: directly compute logit-adjusted CE for o.
            z_o = res["output_v"][:, 1, :]
            logits_o = vocab_logits(z_o, t_o, self.cfg.temperature)
            freq = lo_adj["freq"].to(logits_o.device).clamp_min(1e-8)
            logits_o = logits_o + lo_adj["tau"] * torch.log(freq)
            lo = F.cross_entropy(logits_o, obj_label)

        # --- Bank consistency（训练期记忆库的偏置加在 pair logits 上）---
        # ``mb_bias`` 由 engine 用 GT 标签构建的 bank 在 no_grad 下算出，
        # 梯度只回传到模型自身 z_c；Stage 1 不使用 lc，跳过。
        mb_bias = res.get("mb_bias")
        if mb_bias is not None and not is_stage1:
            z_c = res["output_v"][:, 2, :]
            # logits *= (1 + scale·tanh(bias))：bank 通过 sigmoidal gate
            # 放大/抑制各类 logits，而非线性平移。gate=1 时无影响。
            gate_scale = self.cfg.get("memory_bank_gate_scale", 0.1)
            logits_c = vocab_logits(z_c, t_c, self.cfg.temperature)
            gate = 1.0 + gate_scale * torch.tanh(mb_bias)
            lc = F.cross_entropy(logits_c * gate, pair_label)

        # --- Auxiliary object loss（Stage 1 self-consistency on selected patches）---
        aux_lo = torch.zeros((), device=d)
        if is_stage1 and "aux_o" in res:
            aux_logits = vocab_logits(res["aux_o"], t_o, self.cfg.temperature)
            aux_lo = F.cross_entropy(aux_logits, obj_label)

        if is_stage1:
            total = lo + self.lambda_aux_obj * aux_lo
        else:
            total = la + lo + lc

        return {
            "loss_attr": la if not is_stage1 else torch.zeros_like(la),
            "loss_obj": lo,
            "loss_comp": lc if not is_stage1 else torch.zeros_like(lc),
            "loss_aux_obj": aux_lo,
            "total_loss": total,
        }
