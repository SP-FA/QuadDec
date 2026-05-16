import torch
from torch import nn
import torch.nn.functional as F

from model import CLIP, DETREncoder, DETRDecoder
from model.FFN import PredictHead


class QuadDec(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.auxiliary = cfg.auxiliary_loss
        self.backbone = CLIP(cfg.pretrained)

        self.encoder = DETREncoder(
            cfg.dim,
            cfg.dim_ffn,
            cfg.dropout,
            cfg.activation,
            cfg.n_heads,
            cfg.num_layers,
        )
        self.decoder = DETRDecoder(
            cfg.dim,
            cfg.dim_ffn,
            cfg.dropout,
            cfg.activation,
            cfg.n_heads,
            cfg.num_layers,
            cfg.num_query,
        )
        self.pred = PredictHead(cfg.dim)
    
    def forward(self, batch):
        image = batch["image"]
        comp = batch["comp"]
        attr = batch["attr"]
        obj = batch["obj"]

        _, image_feat, comp_cls, _ = self.backbone.encode_pair(comp, image)
        attr_cls, _ = self.backbone.encode_text(attr)
        obj_cls, _ = self.backbone.encode_text(obj)

        feat = self.encoder(image_feat)
        feat_cls = F.normalize(feat, dim=-1)

        intermediate = self.decoder(feat)
        if self.auxiliary:
            output = []
            intermediate = intermediate[:, :, :3, :]
            for i in intermediate:
                i = self.pred(i)
                output.append(i)
            output = torch.stack(output)
        else:
            output = intermediate[-1, :, :3, :]
            output = self.pred(output)
        return {
            "t_a": attr_cls,
            "t_o": obj_cls,
            "t_c": comp_cls,
            "feat": feat_cls,
            "output": output,
        }
