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
        masks = res["patch_masks"].float()
        if masks.shape[1] < 2 or self.cfg.get("sparse_patch_mode", "none") == "none":
            ld = torch.zeros((), device=d)
        else:
            normalized = masks / masks.sum(-1, keepdim=True).clamp_min(1.)
            similarity = normalized @ normalized.transpose(1, 2)
            ld = (similarity.sum((1, 2)) - similarity.diagonal(dim1=1, dim2=2).sum(1)).mean() / (masks.shape[1] * (masks.shape[1] - 1))

        # --- 反事实损失 ---
        l_cf = torch.zeros((), device=d)
        l_cf_same = torch.zeros((), device=d)
        l_cf_diff = torch.zeros((), device=d)
        if self.use_counterfactual and "output_v_cf" in res:
            output_v_cf = res["output_v_cf"]
            perm = res["cf_perm"]
            cf_obj_label = obj_label[perm]

            same_mask = obj_label.eq(cf_obj_label)
            diff_mask = ~same_mask

            # 同 object: 应正确预测 → CE
            if same_mask.any():
                la_s, lo_s, lc_s = classification_loss(
                    output_v_cf[same_mask],
                    t_a, t_o, t_c,
                    attr_label[same_mask],
                    obj_label[same_mask],
                    pair_label[same_mask],
                    self.cfg.temperature,
                )
                l_cf_same = la_s + lo_s + lc_s

            # 不同 object: 应无法预测 → KL(Uniform)
            if diff_mask.any():
                cf = output_v_cf[diff_mask]
                l_cf_diff = (
                    counterfactual_loss(cf[:, 0, :], self.cfg.temperature)
                    + counterfactual_loss(cf[:, 1, :], self.cfg.temperature)
                    + counterfactual_loss(cf[:, 2, :], self.cfg.temperature)
                ) / 3.0

            l_cf = l_cf_same + l_cf_diff

        total = la + lo + lc + self.lambda_diversity * ld
        if self.use_counterfactual:
            total = total + self.lambda_counterfactual * l_cf

        return {
            "loss_attr": la,
            "loss_obj": lo,
            "loss_comp": lc,
            "loss_diversity": ld,
            "loss_counterfactual": l_cf,
            "loss_cf_same": l_cf_same,
            "loss_cf_diff": l_cf_diff,
            "total_loss": total,
        }
