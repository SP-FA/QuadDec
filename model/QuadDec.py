import torch
from torch import nn
import torch.nn.functional as F

from model import CLIP, DETREncoder, DETRDecoder, CLIP2
from model.FFN import PredictHead
from dataset.base_dataset import BaseDataset


class QuadDec(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.auxiliary = cfg.auxiliary_loss
        # self.backbone = CLIP(cfg.pretrained)
        self.backbone = CLIP2(cfg.clip_arch)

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
    
    def forward(self, batch):
        image = batch["image"].to(next(self.parameters()).device)

        # image_cls, image_feat, comp_cls, _ = self.backbone.encode_pair(comp, image)
        # attr_cls, _ = self.backbone.encode_text(attr)
        # obj_cls, _ = self.backbone.encode_text(obj)

        img_cls, img_feat = self.backbone.encode_image(image.type(self.backbone.dtype))
        img_cls = img_cls.unsqueeze(1)

        a = self.pred_a(img_cls)
        o = self.pred_o(img_cls)
        c = self.pred_c(img_cls)

        a = a / a.norm(p=2, dim=-1, keepdim=True)
        o = o / o.norm(p=2, dim=-1, keepdim=True)
        c = c / c.norm(p=2, dim=-1, keepdim=True)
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
            "feat": img_feat,
            "output": output,
        }
