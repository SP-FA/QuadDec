import torch
from torch import nn

from model.clip import CLIP2
from model.attention import MultiHeadAttention
from model.FFN import PredictHead
from model.sparse_patch import SparsePatchSelector


class CSPQ(nn.Module):
    """Conditional sparse primitive queries: a one-pass ARTQ control model."""
    def __init__(self, cfg):
        super().__init__()
        self.dim, self.num_types = cfg.dim, cfg.get("num_attr_types", 6)
        self.queries_per_type = cfg.get("queries_per_type", 2)
        self.backbone = CLIP2(cfg.clip_arch, layer_indices=cfg.get("layer_indices", [-1]), use_adapter=cfg.get("use_adapter", False), adapter_dim=cfg.get("adapter_dim", 64), adapter_dropout=cfg.get("adapter_dropout", 0.1), use_lora=cfg.get("use_lora", False), lora_rank=cfg.get("lora_rank", 8), lora_alpha=cfg.get("lora_alpha", 16.0))
        self.object_query = nn.Parameter(torch.randn(1, 1, self.dim) * .02)
        self.type_queries = nn.Parameter(torch.randn(self.num_types, self.queries_per_type, self.dim) * .02)
        self.object_attn = MultiHeadAttention(self.dim, cfg.n_heads, cfg.dropout)
        self.attribute_attn = MultiHeadAttention(self.dim, cfg.n_heads, cfg.dropout)
        self.selector = SparsePatchSelector(self.dim, cfg.get("sparse_patch_ratio", 1.0), cfg.get("sparse_patch_mode", "none"))
        self.router = nn.Sequential(nn.Linear(self.dim * 2, self.dim), nn.GELU(), nn.Linear(self.dim, self.num_types))
        self.attr_head, self.obj_head = PredictHead(self.dim), PredictHead(self.dim)
        self.pair_head = nn.Sequential(nn.Linear(self.dim * 2, self.dim), nn.LayerNorm(self.dim), nn.GELU(), nn.Linear(self.dim, self.dim))

    def set_vocab_embeddings(self, vocab_embed):
        for name, value in zip(("vocab_t_a", "vocab_t_o", "vocab_t_c"), vocab_embed):
            self.register_buffer(name, value, persistent=False)

    def forward(self, batch, return_attention=False):
        image = batch["image"].to(next(self.parameters()).device)
        global_feature, patches = self.backbone.encode_image(image.type(self.backbone.dtype))
        b = patches.shape[0]
        object_feature, object_attn = self.object_attn(self.object_query.expand(b, -1, -1), patches, patches)
        object_feature = object_feature.squeeze(1)
        type_logits = self.router(torch.cat([global_feature, object_feature], -1))
        queries = torch.einsum("bk,kqd->bqd", type_logits.softmax(-1), self.type_queries) + object_feature.unsqueeze(1)
        selected, mask = self.selector(patches, object_feature)
        attribute_tokens, attr_attn = self.attribute_attn(queries, selected, selected)
        a = self.attr_head(attribute_tokens.mean(1)).squeeze(1)
        o = self.obj_head(object_feature).squeeze(1)
        epsilon = self.pair_head(torch.cat([a, o], -1))
        result = {
            "output_v": torch.stack([a, o, epsilon, torch.zeros_like(epsilon)], 1), 
            "type_logits": type_logits.unsqueeze(1), 
            "patch_masks": mask.unsqueeze(1)
        }
        if return_attention:
            result.update({
                "attention": {"object": object_attn, "attribute": attr_attn}, 
                "img_feat": patches, 
                "img_paths": batch.get("image_paths", [])
            })
        return result
