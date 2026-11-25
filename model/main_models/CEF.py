import torch
from torch import nn

from model import CLIP2
from model.conditional_decoder import ConditionalEvidenceDecoder
from model.FFN import PredictHead


class CEF4Img(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.current_epoch = -1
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
            vocab_text_chunk_size=cfg.get("vocab_text_chunk_size", 1024),
            use_prompt_amp=cfg.get("use_prompt_amp", False),
            prompt_amp_dtype=cfg.get("prompt_amp_dtype", "float16"),
            prompt_progress=cfg.get("prompt_progress", True),
            attr_dropout=cfg.get("attr_dropout", 0.0),
        )

        self.decoder = ConditionalEvidenceDecoder(
            cfg.dim,
            cfg.dim_ffn,
            cfg.dropout,
            cfg.activation,
            cfg.n_heads,
            cfg.num_layers,
        )
        self.a_head = PredictHead(cfg.dim, cfg.get("head_hidden_mult", 2), cfg.get("head_dropout", 0.2))
        self.o_head = PredictHead(cfg.dim, cfg.get("head_hidden_mult", 2), cfg.get("head_dropout", 0.2))
        self.c_head = PredictHead(cfg.dim, cfg.get("head_hidden_mult", 2), cfg.get("head_dropout", 0.2))
        self.composition_fusion = nn.Sequential(
            nn.Linear(3 * cfg.dim, cfg.dim),
            nn.LayerNorm(cfg.dim),
            nn.GELU(),
            nn.Linear(cfg.dim, cfg.dim),
        )

    def set_epoch(self, epoch_id):
        self.current_epoch = epoch_id
    
    def forward(self, batch):
        image = batch["image"].to(next(self.parameters()).device)
        img_cls, img_feat = self.backbone.encode_image(image.type(self.backbone.dtype))

        features = self.decoder(img_feat, img_global=img_cls)

        a = self.a_head(features[:, 0, :])
        o = self.o_head(features[:, 1, :])
        c = self.c_head(features[:, 2, :])
        output = torch.stack([a, o, c], dim=1)  # [B, 3, C]
        composition_base = self.composition_fusion(torch.cat([a, o, a * o], dim=-1))
        composition_feature = composition_base + c
        result = {
            "output": output,
            "composition_feature": composition_feature,
        }
        vocab_text = self.backbone.get_vocab_text_features(self.current_epoch)
        if vocab_text is not None:
            result["vocab_t_a"], result["vocab_t_o"], result["vocab_t_c"] = vocab_text
        return result


class CEF(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.image = CEF4Img(cfg)

    def set_epoch(self, epoch_id):
        self.image.set_epoch(epoch_id)
    
    def forward(self, batch):
        res_v = self.image(batch)
        result = {
            "output_v": res_v["output"],
            "composition_feature": res_v["composition_feature"],
        }
        for key in ("vocab_t_a", "vocab_t_o", "vocab_t_c"):
            if key in res_v:
                result[key] = res_v[key]
        return result
  
