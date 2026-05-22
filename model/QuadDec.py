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
        self.pred_a = PredictHead(cfg.dim)
        self.pred_o = PredictHead(cfg.dim)
        self.pred_epsilon = PredictHead(cfg.dim)
        self.pred_delta = PredictHead(cfg.dim)

    def set_cls_vocab_embeddings(self, vocab_embed: tuple[torch.tensor]):
        """Register full-vocabulary CLIP text embeddings (attr / obj / pair), built once before training"""
        t_a, t_o, t_c = vocab_embed
        self.register_buffer("cls_vocab_t_a", t_a, persistent=False)
        self.register_buffer("cls_vocab_t_o", t_o, persistent=False)
        self.register_buffer("cls_vocab_t_c", t_c, persistent=False)
    
    def forward(self, batch):
        image = batch["image"].to(next(self.parameters()).device)
        img_cls, img_feat = self.backbone.encode_image(image.type(self.backbone.dtype))
        img_cls = img_cls.unsqueeze(1)

        feat = self.encoder(img_feat)
        feat_cls = F.normalize(feat, dim=-1, eps=1e-8)

        intermediate = self.decoder(img_feat)
        if self.auxiliary:
            output = []
            for i in intermediate:
                a = self.pred_a(i[:, 0, :].unsqueeze(1))
                o = self.pred_o(i[:, 1, :].unsqueeze(1))
                epsilon = self.pred_epsilon(i[:, 2, :].unsqueeze(1))
                delta = self.pred_delta(i[:, 3:, :])
                output.append(torch.cat([a, o, epsilon, delta], dim=1))
            output = torch.stack(output)
        else:
            output = intermediate[-1, :, :, :]
            a = self.pred_a(output[:, 0, :].unsqueeze(1))
            o = self.pred_o(output[:, 1, :].unsqueeze(1))
            epsilon = self.pred_epsilon(output[:, 2, :].unsqueeze(1))
            delta = self.pred_delta(output[:, 3:, :])
            output = torch.cat([a, o, epsilon, delta], dim=1)
        return {
            "feat": feat_cls,
            "output": output,
        }


class FeatureDisentangleNet(nn.Module):
    def __init__(self, dim):
        super().__init__()
        # 共享编码器：输入是三个向量拼接
        self.encoder = nn.Sequential(
            nn.Linear(3 * dim, dim),
            nn.LayerNorm(dim),
            nn.ReLU(),
            nn.Linear(dim, dim)
        )
        # 四个解耦头
        self.a_head = nn.Linear(dim, dim)
        self.o_head = nn.Linear(dim, dim)
        self.delta_head = nn.Linear(dim, dim)
        self.eps_head = nn.Linear(dim, dim)

    def forward(self, t_a, t_o, t_c):
        # 输入拼接
        x = torch.cat([t_a, t_o, t_c], dim=-1)
        shared_feat = self.encoder(x)
        # 解耦四个特征
        a = self.a_head(shared_feat)
        o = self.o_head(shared_feat)
        delta = self.delta_head(shared_feat)
        epsilon = self.eps_head(shared_feat)
        return a, o, delta, epsilon
    

class QuadDec4Text(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.auxiliary = cfg.auxiliary_loss
        # self.backbone = CLIP(cfg.pretrained)
        self.backbone = CLIP2(cfg.clip_arch)
        self.head = FeatureDisentangleNet(512)

    def set_cls_vocab_embeddings(
        self,
        vocab_t_a: torch.Tensor,
        vocab_t_o: torch.Tensor,
        vocab_t_c: torch.Tensor,
    ) -> None:
        """Register full-vocabulary CLIP text embeddings (attr / obj / pair), built once before training"""
        self.register_buffer("cls_vocab_t_a", vocab_t_a, persistent=False)
        self.register_buffer("cls_vocab_t_o", vocab_t_o, persistent=False)
        self.register_buffer("cls_vocab_t_c", vocab_t_c, persistent=False)
    
    def forward(self, batch):
        # image = batch["image"].to(next(self.parameters()).device)
        # img_cls, img_feat = self.backbone.encode_image(image.type(self.backbone.dtype))
        # img_cls = img_cls.unsqueeze(1)

        t_a = self.cls_vocab_t_a[batch["attr_label"]]  # [B, C]
        t_o = self.cls_vocab_t_o[batch["obj_label" ]]
        t_c = self.cls_vocab_t_c[batch["pair_label"]]

        # 解耦文本特征
        # t_a = a + delta
        # t_o = o + delta
        # t_c = a + o + delta + epsilon
        a, o, delta, epsilon = self.head(t_a, t_o, t_c)
        return {
            "a": a,
            "o": o,
            "delta": delta,
            "epsilon": epsilon,
        }
