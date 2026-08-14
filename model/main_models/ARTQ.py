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
        self.current_epoch = -1
        self.num_types = cfg.num_attr_types
        self.rounds = cfg.refinement_steps
        self.queries_per_type = cfg.queries_per_type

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
        self.o_query = nn.Parameter(torch.randn(1, 1, self.dim) * 0.02)
        self.type_queries = nn.Parameter(torch.randn(self.num_types, self.queries_per_type, self.dim) * 0.02)

        self.cross_attn_o = MultiHeadAttention(self.dim, cfg.n_heads, cfg.dropout)
        self.cross_attn_a = MultiHeadAttention(self.dim, cfg.n_heads, cfg.dropout)

        self.selector = SparsePatchSelector(self.dim, cfg.get("sparse_patch_ratio", 1.0), cfg.get("sparse_patch_mode", "none"))
        self.router = nn.Sequential(nn.Linear(self.dim * 3, self.dim), nn.GELU(), nn.Linear(self.dim, self.num_types))
        self.state_cell = nn.GRUCell(self.dim * 2, self.dim)

        self.a_head = PredictHead(self.dim)
        self.o_head = PredictHead(self.dim)
        self.c_head = nn.Sequential(
            nn.Linear(self.dim * 2, self.dim), 
            nn.LayerNorm(self.dim), 
            nn.GELU(), 
            nn.Linear(self.dim, self.dim)
        )

    def set_vocab_embeddings(self, vocab_embed):
        t_a, t_o, t_c = vocab_embed
        self.register_buffer("vocab_t_a", t_a, persistent=False)
        self.register_buffer("vocab_t_o", t_o, persistent=False)
        self.register_buffer("vocab_t_c", t_c, persistent=False)

    def set_epoch(self, epoch_id):
        self.current_epoch = epoch_id

    def forward(self, batch, return_attention=False):
        image = batch["image"].to(next(self.parameters()).device)
        img_cls, patches = self.backbone.encode_image(image.type(self.backbone.dtype))
        B = patches.shape[0]

        x_o, attn_o = self.cross_attn_o(self.o_query.expand(B, -1, -1), patches, patches)
        x_o = x_o.squeeze(1)

        state = img_cls
        type_logits, masks, attns_a = [], [], []
        for _ in range(self.rounds):
            logits = self.router(torch.cat([img_cls, x_o, state], dim=-1))
            probabilities = logits.softmax(dim=-1)
            queries = torch.einsum("bk,kqd->bqd", probabilities, self.type_queries)

            selected, mask = self.selector(patches, state)
            x_a, attn_a = self.cross_attn_a(queries, selected, selected)
            x_a = x_a.mean(dim=1)
            state = self.state_cell(torch.cat([x_a, x_o], dim=-1), state)

            type_logits.append(logits)
            masks.append(mask)
            attns_a.append(attn_a)

        a = self.a_head(x_a).squeeze(1)
        o = self.o_head(x_o).squeeze(1)
        epsilon = self.c_head(torch.cat([a, o], dim=-1))
        delta = torch.zeros_like(epsilon)

        result = {
            "output_v": torch.stack([a, o, epsilon, delta], dim=1), 
            "type_logits": torch.stack(type_logits, dim=1), 
            "patch_masks": torch.stack(masks, dim=1)
        }
        if return_attention:
            result.update({
                "attention": {"object": attn_o, "attribute": attns_a}, 
                "img_feat": patches, 
                "img_paths": batch.get("image_paths", [])
            })

        vocab_text = self.backbone.get_vocab_text_features(self.current_epoch)
        if vocab_text is not None:
            result["vocab_t_a"], result["vocab_t_o"], result["vocab_t_c"] = vocab_text
        return result
