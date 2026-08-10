import torch
from torch import nn
import torch.nn.functional as F

from model.clip import CLIP2
from model.attention import MultiHeadAttention
from model.FFN import PredictHead
from model.sparse_patch import SparsePatchSelector


class ARTQ(nn.Module):
    """Annotation-aware recursive type-querying for closed-world CZSL."""

    def __init__(self, cfg):
        super().__init__()
        self.dim = cfg.dim
        self.num_types = cfg.get("num_attr_types", 6)
        self.rounds = cfg.get("refinement_steps", 2)
        self.queries_per_type = cfg.get("queries_per_type", 2)
        self.backbone = CLIP2(
            cfg.clip_arch, layer_indices=cfg.get("layer_indices", [-1]),
            use_adapter=cfg.get("use_adapter", False), adapter_dim=cfg.get("adapter_dim", 64),
            adapter_dropout=cfg.get("adapter_dropout", 0.1), use_lora=cfg.get("use_lora", False),
            lora_rank=cfg.get("lora_rank", 8), lora_alpha=cfg.get("lora_alpha", 16.0),
        )
        self.object_query = nn.Parameter(torch.randn(1, 1, self.dim) * 0.02)
        self.type_queries = nn.Parameter(torch.randn(self.num_types, self.queries_per_type, self.dim) * 0.02)
        self.object_attn = MultiHeadAttention(self.dim, cfg.n_heads, cfg.dropout)
        self.attribute_attn = MultiHeadAttention(self.dim, cfg.n_heads, cfg.dropout)
        self.selector = SparsePatchSelector(self.dim, cfg.get("sparse_patch_ratio", 1.0), cfg.get("sparse_patch_mode", "none"))
        self.router = nn.Sequential(nn.Linear(self.dim * 3, self.dim), nn.GELU(), nn.Linear(self.dim, self.num_types))
        self.state_cell = nn.GRUCell(self.dim * 2, self.dim)
        self.attr_head, self.obj_head = PredictHead(self.dim), PredictHead(self.dim)
        self.pair_head = nn.Sequential(nn.Linear(self.dim * 2, self.dim), nn.LayerNorm(self.dim), nn.GELU(), nn.Linear(self.dim, self.dim))

    def set_vocab_embeddings(self, vocab_embed):
        t_a, t_o, t_c = vocab_embed
        self.register_buffer("vocab_t_a", t_a, persistent=False)
        self.register_buffer("vocab_t_o", t_o, persistent=False)
        self.register_buffer("vocab_t_c", t_c, persistent=False)

    def forward(self, batch, return_attention=False):
        image = batch["image"].to(next(self.parameters()).device)
        global_feature, patches = self.backbone.encode_image(image.type(self.backbone.dtype))
        batch_size = patches.shape[0]
        object_feature, object_attn = self.object_attn(
            self.object_query.expand(batch_size, -1, -1), patches, patches
        )
        object_feature = object_feature.squeeze(1)
        state = global_feature
        type_logits, masks, attentions = [], [], []
        attribute_feature = global_feature
        for _ in range(self.rounds):
            logits = self.router(torch.cat([global_feature, object_feature, state], dim=-1))
            probabilities = logits.softmax(dim=-1)
            queries = torch.einsum("bk,kqd->bqd", probabilities, self.type_queries)
            selected, mask, _ = self.selector(patches, state)
            attended, attn = self.attribute_attn(queries, selected, selected)
            attribute_feature = attended.mean(dim=1)
            state = self.state_cell(torch.cat([attribute_feature, object_feature], dim=-1), state)
            type_logits.append(logits)
            masks.append(mask)
            attentions.append(attn)

        a = self.attr_head(attribute_feature).squeeze(1)
        o = self.obj_head(object_feature).squeeze(1)
        epsilon = self.pair_head(torch.cat([a, o], dim=-1))
        delta = torch.zeros_like(epsilon)
        result = {"output_v": torch.stack([a, o, epsilon, delta], dim=1), "type_logits": torch.stack(type_logits, dim=1), "patch_masks": torch.stack(masks, dim=1)}
        if return_attention:
            result.update({"attention": {"object": object_attn, "attribute": attentions}, "img_feat": patches, "img_paths": batch.get("image_paths", [])})
        return result
