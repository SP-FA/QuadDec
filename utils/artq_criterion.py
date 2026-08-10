import torch.nn.functional as F

from utils.criterion import SetCriterion, classification_loss


class ARTQCriterion(SetCriterion):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.lambda_type = cfg.get("lambda_type", 0.2)

    def set_attr_type_ids(self, ids):
        import torch
        self.register_buffer("attr_type_ids", torch.tensor(ids, dtype=torch.long), persistent=False)

    def forward(self, res, batch, model):
        device = res["output_v"].device
        l_a, l_o, l_c = classification_loss(res["output_v"], model, self.vocab_t_a, self.vocab_t_o, self.vocab_t_c, batch["attr_label"].to(device), batch["obj_label"].to(device), batch["pair_label"].to(device), self.cfg.temperature)
        target_types = self.attr_type_ids[batch["attr_label"].to(device)]
        l_type = F.cross_entropy(res["type_logits"].flatten(0, 1), target_types.unsqueeze(1).expand(-1, res["type_logits"].shape[1]).flatten())
        total = l_a + l_o + l_c + self.lambda_type * l_type
        return {"loss_attr": l_a, "loss_obj": l_o, "loss_comp": l_c, "loss_type": l_type, "total_loss": total}
