import torch.nn.functional as F

from utils.criterions.criterion import SetCriterion, classification_loss


class ARTQCriterion(SetCriterion):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.lambda_type = cfg.get("lambda_type", 0.2)

    def set_attr_type_ids(self, ids):
        import torch
        self.register_buffer("attr_type_ids", torch.tensor(ids, dtype=torch.long), persistent=False)

    def forward(self, res, batch, model):
        D = res["output_v"].device
        l_a, l_o, l_c = classification_loss(
            res["output_v"], 
            model, 
            self.vocab_t_a, 
            self.vocab_t_o, 
            self.vocab_t_c, 
            batch["attr_label"].to(D), 
            batch["obj_label"].to(D), 
            batch["pair_label"].to(D), 
            self.cfg.temperature
        )
        attr_type_ids = self.attr_type_ids.to(D)
        target_types = attr_type_ids[batch["attr_label"].to(D)]
        l_type = F.cross_entropy(res["type_logits"].flatten(0, 1), target_types.unsqueeze(1).expand(-1, res["type_logits"].shape[1]).flatten())
        return {
            "loss_attr": l_a, 
            "loss_obj": l_o,
            "loss_comp": l_c, 
            "loss_type": l_type, 
            "total_loss": l_a + l_o + l_c + self.lambda_type * l_type
        }
