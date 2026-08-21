import torch
from utils.criterions.criterion import SetCriterion, classification_loss


class CORECriterion(SetCriterion):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.lambda_diversity = cfg.get("lambda_mask_diversity", .05)

    def forward(self, res, batch, model):
        d = res["output_v"].device
        la, lo, lc = classification_loss(
            res["output_v"], 
            *self._vocab_tensors(res),
            batch["attr_label"].to(d), 
            batch["obj_label"].to(d), 
            batch["pair_label"].to(d), 
            self.cfg.temperature
        )
        masks = res["patch_masks"].float()
        if masks.shape[1] < 2 or self.cfg.get("sparse_patch_mode", "none") == "none":
            ld = torch.zeros((), device=d)
        else:
            normalized = masks / masks.sum(-1, keepdim=True).clamp_min(1.)
            similarity = normalized @ normalized.transpose(1, 2)
            ld = (similarity.sum((1, 2)) - similarity.diagonal(dim1=1, dim2=2).sum(1)).mean() / (masks.shape[1] * (masks.shape[1] - 1))
        return {
            "loss_attr": la, 
            "loss_obj": lo, 
            "loss_comp": lc, 
            "loss_diversity": ld, 
            "total_loss": la + lo + lc + self.lambda_diversity * ld
        }
