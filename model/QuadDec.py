import torch
from torch import nn
import torch.nn.functional as F

from model import CLIP, DETREncoder, DETRDecoder, CLIP2
from model.FFN import PredictHead


class QuadDec(nn.Module):
    def __init__(
        self, 
        cfg,
        attributes,
        classes,
        offset,
    ):
        super().__init__()
        self.auxiliary = cfg.auxiliary_loss
        # self.backbone = CLIP(cfg.pretrained)
        self.backbone = CLIP2(attributes=attributes, classes=classes, offset=offset)

        # self.encoder = DETREncoder(
        #     cfg.dim,
        #     cfg.dim_ffn,
        #     cfg.dropout,
        #     cfg.activation,
        #     cfg.n_heads,
        #     cfg.num_layers,
        # )
        # self.decoder = DETRDecoder(
        #     cfg.dim,
        #     cfg.dim_ffn,
        #     cfg.dropout,
        #     cfg.activation,
        #     cfg.n_heads,
        #     cfg.num_layers,
        #     cfg.num_query,
        # )
        self.pred_a = PredictHead(cfg.dim)
        self.pred_o = PredictHead(cfg.dim)
        self.pred_c = PredictHead(cfg.dim)
    
    def forward(self, batch, idx):
        # image = batch["image"]
        # comp = batch["comp"]
        # attr = batch["attr"]
        # obj = batch["obj"]

        # image_cls, image_feat, comp_cls, _ = self.backbone.encode_pair(comp, image)
        # attr_cls, _ = self.backbone.encode_text(attr)
        # obj_cls, _ = self.backbone.encode_text(obj)

        image_cls, attr_cls, obj_cls, comp_cls = self.backbone(batch, idx)
        image_cls = image_cls.unsqueeze(1)

        a = self.pred_a(image_cls)
        o = self.pred_o(image_cls)

        a = a / a.norm(p=2, dim=-1, keepdim=True)
        o = o / o.norm(p=2, dim=-1, keepdim=True)
        c = image_cls / image_cls.norm(p=2, dim=-1, keepdim=True)
        output = torch.cat([a, o, c], dim=1)

        # feat = self.encoder(image_feat)
        # feat_cls = F.normalize(feat, dim=-1)
        # feat_cls = feat

        # intermediate = self.decoder(feat)
        # if self.auxiliary:
        #     output = []
        #     intermediate = intermediate[:, :, :3, :]
        #     for i in intermediate:
        #         a = self.pred_a(i[:, 0, :].unsqueeze(1))
        #         o = self.pred_o(i[:, 1, :].unsqueeze(1))
        #         c = self.pred_c(i[:, 2, :].unsqueeze(1))
        #         output.append(torch.cat([a, o, c], dim=1))
        #     output = torch.stack(output)
        # else:
        #     output = intermediate[-1, :, :3, :]
        #     a = self.pred_a(output[:, 0, :].unsqueeze(1))
        #     o = self.pred_o(output[:, 1, :].unsqueeze(1))
        #     c = self.pred_c(output[:, 2, :].unsqueeze(1))
        #     output = torch.cat([a, o, c], dim=1)
        return {
            "t_a": attr_cls,
            "t_o": obj_cls,
            "t_c": comp_cls,
            "feat": None,
            "output": output,
        }
