import torch
import torch.nn.functional as F
from utils.criterions.criterion import (
    SetCriterion,
    classification_loss,
    counterfactual_loss,
    distribution_focal_loss,
)


class CORECriterion(SetCriterion):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.lambda_diversity = cfg.get("lambda_mask_diversity", .05)
        self.use_counterfactual = cfg.get("use_counterfactual_loss", False)
        self.lambda_counterfactual = cfg.get("lambda_counterfactual", 0.1)
        # --- Scheme 3: two-stage GQA bbox training ---
        self.current_stage = cfg.get("current_stage", "stage2")  # "stage1" | "stage2"
        self.stage1_epochs = cfg.get("stage1_epochs", 0)
        self.lambda_bbox = cfg.get("lambda_bbox", 1.0)
        self.bbox_loss_gamma = cfg.get("bbox_loss_gamma", 2.0)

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

        # --- Stage 1: bbox Distribution Focal Loss ---
        l_bbox = torch.zeros((), device=d)
        if is_stage1:
            has_bbox = batch.get("has_bbox", None)
            scores = res.get("selector_scores")
            bbox_overlap = batch.get("bbox_overlap")

            if has_bbox is not None and scores is not None and bbox_overlap is not None:
                bbox_overlap = bbox_overlap.to(d)          # [B, N] — move to GPU first
                has_mask = has_bbox.to(d).bool()            # [B]
                if has_mask.any():
                    pred = torch.sigmoid(scores[has_mask])  # [M, N]
                    target = bbox_overlap[has_mask]         # [M, N]
                    l_bbox = distribution_focal_loss(
                        pred, target, gamma=self.bbox_loss_gamma,
                    )

        if is_stage1:
            # Stage 1: only object classification + bbox localization
            total = lo + self.lambda_bbox * l_bbox
        else:
            # Stage 2 / normal: full CZSL loss
            total = la + lo + lc + self.lambda_diversity * ld
            if self.use_counterfactual:
                total = total + self.lambda_counterfactual * l_cf

        return {
            "loss_attr": la if not is_stage1 else torch.zeros_like(la),
            "loss_obj": lo,
            "loss_comp": lc if not is_stage1 else torch.zeros_like(lc),
            "loss_diversity": ld,
            "loss_counterfactual": l_cf,
            "loss_bbox": l_bbox,
            "total_loss": total,
        }