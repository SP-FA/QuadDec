import torch
from torch import nn
import torch.nn.functional as F
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

from model import CLIP, DETREncoder, DETRDecoder, CLIP2
from model.FFN import PredictHead
from dataset.base_dataset import BaseDataset


class QuadDec4Img(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.a_q = cfg.a_query
        self.o_q = cfg.o_query
        self.e_q = cfg.epsilon_query
        self.d_q = cfg.delta_query
        self.auxiliary = cfg.auxiliary_loss
        # self.backbone = CLIP(cfg.pretrained)
        self.backbone = CLIP2(
            cfg.clip_arch,
            layer_indices=cfg.get("layer_indices", [-1]),
            use_adapter=cfg.get("use_adapter", False),
            adapter_dim=cfg.get("adapter_dim", 64),
            adapter_dropout=cfg.get("adapter_dropout", 0.1),
            finetune_layers=cfg.get("finetune_layers", 0),
            use_lora=cfg.get("use_lora", False),
            lora_rank=cfg.get("lora_rank", 8),
            lora_alpha=cfg.get("lora_alpha", 16.0),
        )

        # self.encoder = DETREncoder(
        #     cfg.dim,
        #     cfg.dim_ffn,
        #     cfg.dropout,
        #     cfg.activation,
        #     cfg.n_heads,
        #     cfg.num_layers,
        # )
        self.decoder = DETRDecoder(
            cfg.dim,
            cfg.dim_ffn,
            cfg.dropout,
            cfg.activation,
            cfg.n_heads,
            cfg.num_layers,
            self.a_q, self.o_q,
            self.e_q, self.d_q,
            p_block_ao=cfg.get("p_block_ao", 0.0),
            p_block_eps=cfg.get("p_block_eps", 0.0),
            k_query=cfg.get("k_query", 4),
            eps_patch_ratio=cfg.get("eps_patch_ratio", 0.2),
            delta_patch_ratio=cfg.get("delta_patch_ratio", 0.4),
            gumbel_tau=cfg.get("gumbel_tau", 1.0),
        )
        self.pred_a = PredictHead(cfg.dim)
        self.pred_o = PredictHead(cfg.dim)
        self.pred_epsilon = PredictHead(cfg.dim)
        self.pred_delta = PredictHead(cfg.dim)

    def set_vocab_embeddings(self, vocab_embed: tuple[torch.tensor]):
        """Register full-vocabulary CLIP text embeddings (attr / obj / pair), built once before training"""
        t_a, t_o, t_c = vocab_embed
        self.register_buffer("vocab_t_a", t_a, persistent=False)
        self.register_buffer("vocab_t_o", t_o, persistent=False)
        self.register_buffer("vocab_t_c", t_c, persistent=False)
    
    def forward(self, batch, return_attention=False):
        image = batch["image"].to(next(self.parameters()).device)
        img_cls, img_feat = self.backbone.encode_image(image.type(self.backbone.dtype))
        img_cls = img_cls.unsqueeze(1)

        # feat = self.encoder(img_feat)
        # feat_cls = F.normalize(feat, dim=-1, eps=1e-8)

        a_start = 0
        a_end = self.a_q
        o_start = a_end
        o_end = o_start + self.o_q
        e_start = o_end
        e_end = e_start + self.e_q
        d_start = e_end
        d_end = d_start + self.d_q

        if return_attention:
            intermediate, attn_list = self.decoder(img_feat, return_attention=True)
        else:
            intermediate = self.decoder(img_feat)
        if self.auxiliary:
            output = []
            for i in intermediate:
                a = self.pred_a(i[:, a_start:a_end, :])
                o = self.pred_o(i[:, o_start:o_end, :])
                epsilon = self.pred_epsilon(i[:, e_start:e_end, :])
                delta = self.pred_delta(i[:, d_start:, :])
                output.append(torch.cat([a, o, epsilon, delta], dim=1))
            output = torch.stack(output)
        else:
            output = intermediate[-1, :, :, :]
            
            a = self.pred_a(output[:, a_start:a_end, :])
            o = self.pred_o(output[:, o_start:o_end, :])
            epsilon = self.pred_epsilon(output[:, e_start:e_end, :])
            delta = self.pred_delta(output[:, d_start:, :])
            output = torch.cat([a, o, epsilon, delta], dim=1)  # [B, 4, C]
        result = {
            # "feat": feat_cls,
            "output": output,
        }
        if return_attention:
            result["attention"] = attn_list
            result["img_feat"] = img_feat
        return result


class QuadDec(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.image = QuadDec4Img(cfg)
        self.backbone = self.image.backbone
    
    def set_vocab_embeddings(self, vocab_embed):
        self.image.set_vocab_embeddings(vocab_embed)
    
    def forward(self, batch, delta_only=False, return_attention=False):
        res_t = {"output": None}
        res_v = self.image(batch, return_attention=return_attention)
        result = {
            "output_v": res_v["output"],
        }
        if return_attention:
            result["attention"] = res_v.get("attention", [])
            result["img_feat"] = res_v.get("img_feat", None)
            result["img_paths"] = batch.get("image_paths", [])
        return result
  
