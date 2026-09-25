import torch
from utils.criterions.criterion import (
    SetCriterion,
    classification_loss,
    counterfactual_loss,
)


class CORECriterion(SetCriterion):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.lambda_diversity = cfg.get("lambda_mask_diversity", .05)
        self.use_counterfactual = cfg.get("use_counterfactual_loss", False)
        self.lambda_counterfactual = cfg.get("lambda_counterfactual", 0.1)

    def forward(self, res, batch, model):
        d = res["output_v"].device
        t_a, t_o, t_c = self._vocab_tensors(res)
        attr_label = batch["attr_label"].to(d)
        obj_label = batch["obj_label"].to(d)
        pair_label = batch["pair_label"].to(d)

        # --- 正常分类损失 ---
        la, lo, lc = classification_loss(
            res["output_v"],
            t_a, t_o, t_c,
            attr_label, obj_label, pair_label,
            self.cfg.temperature,
        )

        # --- mask diversity 损失 ---
        # Prefer soft continuous weights (ste / gumbel / learned) so
        # diversity is a genuinely optimisable signal.  Fall back to
        # the old hard-mask computation for backward compatibility.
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

        # --- 反事实损失 ---
        # perm 已保证每个样本拿到不同类的 o_query（见 CORE.forward），
        # 因此所有样本都应趋于均匀分布 → KL(Uniform)
        l_cf = torch.zeros((), device=d)
        if self.use_counterfactual and "output_v_cf" in res:
            cf = res["output_v_cf"]
            l_cf = counterfactual_loss(cf[:, 0, :], self.cfg.temperature)

        total = la + lo + lc + self.lambda_diversity * ld
        if self.use_counterfactual:
            total = total + self.lambda_counterfactual * l_cf

        return {
            "loss_attr": la,
            "loss_obj": lo,
            "loss_comp": lc,
            "loss_diversity": ld,
            "loss_counterfactual": l_cf,
            "total_loss": total,
        }
