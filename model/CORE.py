import torch
from torch import nn

from model.clip import CLIP2
from model.attention import MultiHeadAttention
from model.FFN import PredictHead
from model.sparse_patch import SparsePatchSelector


class CORE(nn.Module):
    """Conditional Object-guided Residual Evidence for closed-world CZSL.

    It does not predict auxiliary attributes.  Each round retrieves evidence
    for the single benchmark target and removes only selected evidence before
    the next round, so subsequent queries must inspect complementary patches.
    """
    def __init__(self, cfg):
        super().__init__()
        self.dim, self.rounds = cfg.dim, cfg.get("refinement_steps", 2)
        self.backbone = CLIP2(cfg.clip_arch, layer_indices=cfg.get("layer_indices", [-1]), use_adapter=cfg.get("use_adapter", False), adapter_dim=cfg.get("adapter_dim", 64), adapter_dropout=cfg.get("adapter_dropout", .1), use_lora=cfg.get("use_lora", False), lora_rank=cfg.get("lora_rank", 8), lora_alpha=cfg.get("lora_alpha", 16.0))
        self.object_query = nn.Parameter(torch.randn(1, 1, self.dim) * .02)
        self.attribute_query = nn.Parameter(torch.randn(1, 2, self.dim) * .02)
        self.object_attn = MultiHeadAttention(self.dim, cfg.n_heads, cfg.dropout)
        self.attribute_attn = MultiHeadAttention(self.dim, cfg.n_heads, cfg.dropout)
        self.selector = SparsePatchSelector(self.dim, cfg.get("sparse_patch_ratio", 1.), cfg.get("sparse_patch_mode", "none"))
        self.state_cell = nn.GRUCell(self.dim * 2, self.dim)
        self.residual_gate = nn.Sequential(nn.Linear(self.dim * 2, self.dim), nn.Sigmoid())
        self.attr_head, self.obj_head = PredictHead(self.dim), PredictHead(self.dim)
        self.pair_head = nn.Sequential(nn.Linear(self.dim * 2, self.dim), nn.LayerNorm(self.dim), nn.GELU(), nn.Linear(self.dim, self.dim))

    def set_vocab_embeddings(self, vocab_embed):
        for name, value in zip(("vocab_t_a", "vocab_t_o", "vocab_t_c"), vocab_embed): self.register_buffer(name, value, persistent=False)

    def forward(self, batch, return_attention=False):
        image = batch["image"].to(next(self.parameters()).device)
        global_feature, original_patches = self.backbone.encode_image(image.type(self.backbone.dtype))
        b = original_patches.shape[0]
        object_tokens, object_attn = self.object_attn(self.object_query.expand(b, -1, -1), original_patches, original_patches)
        object_feature = object_tokens.squeeze(1)
        state, residual = global_feature, original_patches
        masks, attns, round_features = [], [], []
        for _ in range(self.rounds):
            selected, mask = self.selector(residual, state)
            queries = self.attribute_query.expand(b, -1, -1) + object_feature.unsqueeze(1) + state.unsqueeze(1)
            tokens, attn = self.attribute_attn(queries, selected, selected)
            evidence = tokens.mean(1)
            # A conditional gate makes subtraction conservative and differentiable.
            gate = self.residual_gate(torch.cat([evidence, object_feature], -1)).unsqueeze(1)
            residual = residual - mask.unsqueeze(-1).to(residual.dtype) * gate * evidence.unsqueeze(1)
            state = self.state_cell(torch.cat([evidence, object_feature], -1), state)
            masks.append(mask); attns.append(attn); round_features.append(evidence)
        attribute_feature = torch.stack(round_features, 1).mean(1)
        a, o = self.attr_head(attribute_feature).squeeze(1), self.obj_head(object_feature).squeeze(1)
        epsilon = self.pair_head(torch.cat([a, o], -1))
        result = {"output_v": torch.stack([a, o, epsilon, torch.zeros_like(epsilon)], 1), "patch_masks": torch.stack(masks, 1)}
        if return_attention: result.update({"attention": {"object": object_attn, "attribute": attns}, "img_feat": original_patches, "img_paths": batch.get("image_paths", [])})
        return result
