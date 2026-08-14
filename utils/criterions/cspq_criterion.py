import torch
import torch.nn.functional as F
from utils.criterions.criterion import SetCriterion, classification_loss


class CSPQCriterion(SetCriterion):
    def __init__(self, cfg): 
        super().__init__(cfg)
        self.lambda_type = cfg.get("lambda_type", .2)

    def set_attr_type_ids(self, ids): 
        self.register_buffer("attr_type_ids", torch.tensor(ids, dtype=torch.long), persistent=False)

    def forward(self, res, batch, model):
        d = res["output_v"].device
        la, lo, lc = classification_loss(
            res["output_v"], 
            model, 
            self.vocab_t_a, 
            self.vocab_t_o, 
            self.vocab_t_c, 
            batch["attr_label"].to(d), 
            batch["obj_label"].to(d), 
            batch["pair_label"].to(d), 
            self.cfg.temperature
        )
        attr_type_ids = self.attr_type_ids.to(d)
        lt = F.cross_entropy(res["type_logits"].squeeze(1), attr_type_ids[batch["attr_label"].to(d)])
        return {
            "loss_attr": la, 
            "loss_obj": lo, 
            "loss_comp": lc, 
            "loss_type": lt, 
            "total_loss": la + lo + lc + self.lambda_type * lt
        }
