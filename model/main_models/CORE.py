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
        self.dim = cfg.dim
        self.current_epoch = -1
        self.rounds = cfg.get("refinement_steps", 2)

        self.backbone = CLIP2(
            cfg.clip_arch, 
            layer_indices=cfg.get("layer_indices", [-1]), 
            visual_finetune_method=cfg.get("visual_finetune_method", "none"),
            text_finetune_method=cfg.get("text_finetune_method", "none"),
            finetune_layers=cfg.get("finetune_layers", 0),
            adapter_dim=cfg.get("adapter_dim", 64), 
            adapter_dropout=cfg.get("adapter_dropout", .1), 
            adapter_scalar=cfg.get("adapter_scalar", 1.0),
            lora_rank=cfg.get("lora_rank", 8), 
            lora_alpha=cfg.get("lora_alpha", 16.0),
            vocab_text_chunk_size=cfg.get("vocab_text_chunk_size", 1024),
            use_prompt_amp=cfg.get("use_prompt_amp", False),
            prompt_amp_dtype=cfg.get("prompt_amp_dtype", "float16"),
            prompt_progress=cfg.get("prompt_progress", True),

        )
        self.o_query = nn.Parameter(torch.randn(1, 1, self.dim) * .02)
        self.a_query = nn.Parameter(torch.randn(1, 1, self.dim) * .02)

        self.o_attn = MultiHeadAttention(self.dim, cfg.n_heads, cfg.dropout)
        self.a_attn = MultiHeadAttention(self.dim, cfg.n_heads, cfg.dropout)

        self.selector = SparsePatchSelector(self.dim, cfg.get("sparse_patch_ratio", 1.), cfg.get("sparse_patch_mode", "none"))
        self.state_cell = nn.GRUCell(self.dim * 2, self.dim)
        self.residual_gate = nn.Sequential(
            nn.Linear(self.dim * 2, self.dim), 
            nn.Sigmoid()
        )

        self.a_head = PredictHead(self.dim)
        self.o_head = PredictHead(self.dim)
        self.c_head = nn.Sequential(
            nn.Linear(self.dim * 6, self.dim),
            nn.LayerNorm(self.dim),
            nn.GELU(),
            nn.Linear(self.dim, self.dim)
        )

        self.query_fusion_gate = nn.Sequential(
            nn.Linear(self.dim * 2, self.dim),
            nn.ReLU(),
            nn.Linear(self.dim, 1),
            nn.Sigmoid()
        )

    def set_epoch(self, epoch_id):
        self.current_epoch = epoch_id

    def forward(self, batch, return_attention=False):
        image = batch["image"].to(next(self.parameters()).device)
        img_cls, img_feat, p_a, p_o = self.backbone.encode_image(
            image.type(self.backbone.dtype), return_prompts=True
        )

        B = img_feat.shape[0]

        # LRPM 启用时用实例感知 prompt 替换静态可学习 query
        o_query = p_o if p_o is not None else self.o_query.expand(B, -1, -1)
        a_query = p_a if p_a is not None else self.a_query.expand(B, -1, -1)

        o_feat, attn_o = self.o_attn(o_query, img_feat, img_feat)
        o_feat = o_feat.squeeze(1)  # [B, C]

        state, residual = img_cls, img_feat
        masks, attns_a, round_feats = [], [], []
        for _ in range(self.rounds):
            selected, mask = self.selector(residual, state)

            ao_fusion = self.query_fusion_gate(torch.cat([o_feat, state], dim=-1)).unsqueeze(-1)  # [B, 1, 1]
            queries = (ao_fusion * a_query + (1 - ao_fusion) * o_feat.unsqueeze(1) + state.unsqueeze(1)) / 2
            evidence, attn_a = self.a_attn(queries, selected, selected)  # [B, 2, C]
            # evidence = evidence.mean(1)
            evidence = evidence.squeeze(1)  # [B, C]

            # A conditional gate makes subtraction conservative and differentiable
            gate = self.residual_gate(torch.cat([evidence, o_feat], -1)).unsqueeze(1)  # [B, 1, C]
            residual = residual - mask.unsqueeze(-1) * gate * evidence.unsqueeze(1)
            state = self.state_cell(torch.cat([evidence, o_feat], -1), state)
            masks.append(mask)
            attns_a.append(attn_a)
            round_feats.append(evidence)

        a_feat = torch.stack(round_feats, 1).mean(1)
        a = self.a_head(a_feat).squeeze(1)
        o = self.o_head(o_feat).squeeze(1)
        epsilon = self.c_head(torch.cat([a, o, a_feat, o_feat, state, img_cls], -1))

        result = {
            "output_v": torch.stack([a, o, epsilon, torch.zeros_like(epsilon)], 1), 
            "patch_masks": torch.stack(masks, 1)
        }
        if return_attention: 
            result.update({
                "attention": {"object": attn_o, "attribute": attns_a}, 
                "img_feat": img_feat, 
                "img_paths": batch.get("image_paths", [])
            })

        vocab_text = self.backbone.get_vocab_text_features(self.current_epoch)
        if vocab_text is not None:
            result["vocab_t_a"], result["vocab_t_o"], result["vocab_t_c"] = vocab_text
        return result
