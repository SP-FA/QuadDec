import torch
from torch import nn

from model import CLIP2
from model.conditional_decoder import ConditionalEvidenceDecoder
from model.FFN import PredictHead


class CEF4Img(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.auxiliary = cfg.auxiliary_loss
        self.current_epoch = -1
        # self.backbone = CLIP(cfg.pretrained)
        self.backbone = CLIP2(
            cfg.clip_arch,
            layer_indices=cfg.get("layer_indices", [-1]),
            visual_finetune_method=cfg.get("visual_finetune_method", "none"),
            text_finetune_method=cfg.get("text_finetune_method", "none"),
            finetune_layers=cfg.get("finetune_layers", 0),
            adapter_dim=cfg.get("adapter_dim", 64),
            adapter_dropout=cfg.get("adapter_dropout", 0.1),
            adapter_scalar=cfg.get("adapter_scalar", 1.0),
            lora_rank=cfg.get("lora_rank", 8),
            lora_alpha=cfg.get("lora_alpha", 16.0),
        )

        self.decoder = ConditionalEvidenceDecoder(
            cfg.dim,
            cfg.dim_ffn,
            cfg.dropout,
            cfg.activation,
            cfg.n_heads,
            cfg.num_layers,
        )
        self.pred_a = PredictHead(cfg.dim)
        self.pred_o = PredictHead(cfg.dim)
        self.pred_interaction = PredictHead(cfg.dim)
        self.composition_fusion = nn.Sequential(
            nn.Linear(3 * cfg.dim, cfg.dim),
            nn.LayerNorm(cfg.dim),
            nn.GELU(),
            nn.Linear(cfg.dim, cfg.dim),
        )

    def set_vocab_embeddings(self, vocab_embed: tuple[torch.tensor]):
        """Register full-vocabulary CLIP text embeddings (attr / obj / pair), built once before training"""
        t_a, t_o, t_c = vocab_embed
        self.register_buffer("vocab_t_a", t_a, persistent=False)
        self.register_buffer("vocab_t_o", t_o, persistent=False)
        self.register_buffer("vocab_t_c", t_c, persistent=False)

    def set_epoch(self, epoch_id):
        self.current_epoch = epoch_id
    
    def forward(self, batch, return_attention=False):
        image = batch["image"].to(next(self.parameters()).device)
        img_cls, img_feat = self.backbone.encode_image(image.type(self.backbone.dtype))

        if return_attention:
            features, attn_list = self.decoder(
                img_feat, return_attention=True, img_global=img_cls
            )
        else:
            features = self.decoder(img_feat, img_global=img_cls)

        if self.auxiliary:
            raise NotImplementedError("Auxiliary supervision is not implemented for the single-query decoder.")

        a = self.pred_a(features[:, 0:1, :])
        o = self.pred_o(features[:, 1:2, :])
        interaction = self.pred_interaction(features[:, 2:3, :])
        output = torch.cat([a, o, interaction], dim=1)
        composition_base = self.composition_fusion(torch.cat([a, o, a * o], dim=-1))
        composition_feature = composition_base + interaction
        result = {
            "output": output,
            "composition_feature": composition_feature.squeeze(1),
        }
        if return_attention:
            result["attention"] = attn_list
            result["img_feat"] = img_feat

        vocab_text = self.backbone.get_vocab_text_features(self.current_epoch)
        if vocab_text is not None:
            result["vocab_t_a"], result["vocab_t_o"], result["vocab_t_c"] = vocab_text
        return result


class CEF(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.image = CEF4Img(cfg)
    
    def set_vocab_embeddings(self, vocab_embed):
        self.image.set_vocab_embeddings(vocab_embed)

    def set_epoch(self, epoch_id):
        self.image.set_epoch(epoch_id)
    
    def forward(self, batch, delta_only=False, return_attention=False):
        res_v = self.image(batch, return_attention=return_attention)
        result = {
            "output_v": res_v["output"],
            "composition_feature": res_v["composition_feature"],
        }
        for key in ("vocab_t_a", "vocab_t_o", "vocab_t_c"):
            if key in res_v:
                result[key] = res_v[key]
        if return_attention:
            result["attention"] = res_v.get("attention", [])
            result["img_feat"] = res_v.get("img_feat", None)
            result["img_paths"] = batch.get("image_paths", [])
        return result
  
