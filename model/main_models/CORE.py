import torch
import torch.nn.functional as F
from torch import nn

from model.clip import CLIP2
from model.attention import AttentionBlock, MultiHeadAttention
from model.sparse_patch import last_layer_threshold_mask
from model.FFN import PredictHead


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
        self.layer_indices = cfg.get("layer_indices", [-1])
        self.n_layers = len(self.layer_indices)  # for per-layer score diagnostics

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

        # self.o_attn = AttentionBlock(self.dim, cfg.n_heads, cfg.dropout)
        # self.a_attn = AttentionBlock(self.dim, cfg.n_heads, cfg.dropout)

        self.sparse_patch_ratio = cfg.get("sparse_patch_ratio", 1.)
        self.sparse_patch_temperature = cfg.get("sparse_patch_temperature", 1.0)
        # patch 选择模式："threshold"（末层阈值动态 k）| "ratio"（旧全局固定比例）
        self.patch_select_mode = cfg.get("patch_select_mode", "ratio")
        self.threshold_score = cfg.get("threshold_score", 0.5)
        self.threshold_k_min = cfg.get("threshold_k_min", 5)
        self.threshold_k_max_ratio = cfg.get("threshold_k_max_ratio", 0.5)
        self.threshold_degenerate_eps = cfg.get("threshold_degenerate_eps", 1e-3)
        # self.state_cell = nn.GRUCell(self.dim * 2, self.dim)
        # self.residual_gate = nn.Sequential(
        #     nn.Linear(self.dim * 2, self.dim), 
        #     nn.Sigmoid()
        # )

        self.a_head = PredictHead(self.dim)
        self.o_head = PredictHead(self.dim)
        # self.c_head = nn.Sequential(
        #     nn.Linear(self.dim * 6, self.dim),
        #     nn.LayerNorm(self.dim),
        #     nn.GELU(),
        #     nn.Linear(self.dim, self.dim)
        # )
        self.c_head = nn.Sequential(
            nn.Linear(self.dim * 2, self.dim * 4),
            nn.BatchNorm1d(self.dim * 4),
            nn.ReLU(0.1),
            nn.Dropout(p=0.2),
            nn.Linear(self.dim * 4, self.dim),
        )

        # self.query_fusion_gate = nn.Sequential(
        #     nn.Linear(self.dim * 2, self.dim),
        #     nn.ReLU(),
        #     nn.Linear(self.dim, 1),
        #     nn.Sigmoid()
        # )

    def load_stage1_pretrained(self, ckpt_path):
        """Load Stage-1 pretrained weights for selector, o_attn, o_head, and o_query.

        Only loads parameters whose names exist in both the checkpoint and the
        current model, leaving other parameters (backbone, a_attn, a_head, etc.)
        at their initialized values.
        """
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state_dict = ckpt.get("model_state_dict", ckpt)
        model_dict = self.state_dict()
        # Filter to keys present in both
        matched = {k: v for k, v in state_dict.items()
                   if k in model_dict and model_dict[k].shape == v.shape}
        model_dict.update(matched)
        self.load_state_dict(model_dict)
        num_params = sum(v.numel() for v in matched.values())
        return len(matched), num_params

    def set_epoch(self, epoch_id):
        self.current_epoch = epoch_id

    def _perlayer_score_stats(self, scores, mask):
        """Compute per-layer score statistics for diagnostics."""
        n_patches_per_layer = mask.shape[1] // self.n_layers  # 49 for ViT-B/32
        scores_l = scores.detach().view(-1, self.n_layers, n_patches_per_layer)
        layer_mean = scores_l.mean(-1)  # [B, L]
        layer_std = scores_l.std(-1)    # [B, L]
        layer_k_frac = mask.float().view(-1, self.n_layers, n_patches_per_layer).sum(-1) / mask.float().sum(-1, keepdim=True)

        # Cross-layer normalized score mass: softmax over layers
        # → shows which layer the model focuses on (sums to 1 across layers)
        layer_score_mass = scores_l.sum(-1)  # [B, L]
        layer_focus = layer_score_mass.softmax(-1).mean(0)  # [L]

        stats = {}
        for li in range(self.n_layers):
            stats[f"L{li}_mean"] = round(layer_mean[:, li].mean().item(), 4)
            stats[f"L{li}_std"]  = round(layer_std[:, li].mean().item(), 4)
            stats[f"L{li}_k%"]   = round(layer_k_frac[:, li].mean().item(), 3)
            stats[f"L{li}_foc"]  = round(layer_focus[li].item(), 4)
        return stats

    def _decode_evidence(self, img_cls, img_feat, o_feat, a_query):
        """Multi-round evidence retrieval with residual subtraction.

        Args:
            img_cls:   [B, C]  CLS token.
            img_feat:  [B, N, C]  patch features.
            o_feat:    [B, C]  object query features.
            a_query:   [B, 1, C]  attribute query (instance-aware or static).

        Returns:
            state:       [B, C]  final GRU state.
            masks:       list of [B, N]  per-round sparse-patch masks.
            round_feats: list of [B, C]  per-round evidence features.
            soft_weights: list of [B, N] or None  per-round softmax weights.
            gate_stats:  list of dict  per-round gate statistics (mean/std/min/max/zero_frac/delta_norm).
        r0_scores:   [B, N] or None  raw selector scores from round 0 (for auxiliary losses).
        """
        state, residual = o_feat, img_feat
        masks, round_feats, soft_weights_list, gate_stats_list = [], [], [], []
        r0_scores = None
        n_patches_per_layer = residual.shape[1] // self.n_layers  # 49 for ViT-B/32
        for r_idx in range(self.rounds):
            if r_idx == 0:
                selected, mask, soft_w, scores = self.selector(residual, state, return_scores=True)
                r0_scores = scores
            else:
                scores = None
                selected, mask, soft_w = self.selector(residual, state)

            ao_fusion = self.query_fusion_gate(
                torch.cat([o_feat, state], dim=-1)
            ).unsqueeze(-1)  # [B, 1, 1]
            queries = (
                ao_fusion * a_query
                + (1 - ao_fusion) * o_feat.unsqueeze(1)
                + state.unsqueeze(1)
            ) / 2
            evidence, attn_a = self.a_attn(queries, selected, selected)
            evidence = evidence.squeeze(1)  # [B, C]

            gate = self.residual_gate(
                torch.cat([evidence, o_feat], -1)
            ).unsqueeze(1)  # [B, 1, C]
            residual = residual - mask.unsqueeze(-1) * gate * evidence.unsqueeze(1)
            state = self.state_cell(torch.cat([evidence, o_feat], -1), state)
            masks.append(mask)
            round_feats.append(evidence)
            soft_weights_list.append(soft_w)

            # --- gate / residual diagnostics ---
            _gate_active = (gate * mask.unsqueeze(-1)).detach()
            _delta = (mask.unsqueeze(-1) * gate * evidence.unsqueeze(1)).detach()
            gs = dict(
                gate_mean=round(_gate_active.mean().item(), 4),
                gate_std=round(_gate_active.std().item(), 4),
                gate_min=round(_gate_active.min().item(), 4),
                gate_max=round(_gate_active.max().item(), 4),
                gate_zero_frac=round((_gate_active < 1e-4).float().mean().item(), 4),
                delta_norm=round(_delta.norm(dim=-1).mean().item(), 4),
            )

            # --- per-layer score distribution (2h) ---
            if scores is not None and self.n_layers > 1:
                gs.update(self._perlayer_score_stats(scores, mask))

            gate_stats_list.append(gs)
        return state, masks, round_feats, soft_weights_list, gate_stats_list, r0_scores

    def _build_output(self, round_feats, o_feat, state, img_cls):
        """Build the output_v tensor from evidence features.
        
        Args:
            round_feats: list of [B, C]  per-round evidence features.
            o_feat:      [B, C]  object query features.
            state:       [B, C]  final GRU state.
            img_cls:     [B, C]  CLS token.
        """
        a_feat = torch.stack(round_feats, 1).mean(1)  # [B, C]
        # a_feat = a_feat / a_feat.norm(dim=-1, keepdim=True)
        # o_feat = o_feat / o_feat.norm(dim=-1, keepdim=True)

        a = self.a_head(a_feat)
        o = self.o_head(o_feat)  # [B, C]

        c_feat = torch.cat([a, o], dim=-1)
        c_feat = c_feat / c_feat.norm(dim=-1, keepdim=True)
        # epsilon = self.c_head(
        #     torch.cat([a, o, a_feat, o_feat, state, img_cls], -1)
        # )
        epsilon = self.c_head(c_feat)
        return torch.stack([a, o, epsilon, torch.zeros_like(epsilon)], 1)

    def forward(self, batch, return_attention=False, verbose=False,
                return_mb_data=False):
        image = batch["image"].to(next(self.parameters()).device)
        img_cls, img_feat, p_a, p_o = self.backbone.encode_image(
            image.type(self.backbone.dtype), return_prompts=True
        )

        B = img_feat.shape[0]

        # LRPM 启用时用实例感知 prompt 替换静态可学习 query
        o_query = p_o if p_o is not None else self.o_query.expand(B, -1, -1)
        a_query = p_a if p_a is not None else self.a_query.expand(B, -1, -1)

        # --- 正常前向 ---
        o_feat, attn_o = self.o_attn(o_query, img_feat, img_feat)
        o_feat = o_feat.squeeze(1)  # [B, C]
        
        # === 使用 o_attn 权重替代 selector 进行 patch 选择 ===
        # attn_o: [B, H, 1, N_H] → pool over heads → [B, N]
        scores = attn_o.mean(1).squeeze(1)
        N = scores.shape[-1]

        if self.rounds == 1:
            n_per_layer = N // self.n_layers
            if self.patch_select_mode == "threshold":
                mask, k_sel, degenerate = last_layer_threshold_mask(
                    scores, n_per_layer,
                    threshold=self.threshold_score,
                    k_min=self.threshold_k_min,
                    k_max_ratio=self.threshold_k_max_ratio,
                    degenerate_eps=self.threshold_degenerate_eps,
                )
            else:
                k = max(1, int(N * self.sparse_patch_ratio))
                _, topk_idx = scores.topk(k, dim=-1)
                mask = torch.zeros(B, N, dtype=torch.bool, device=scores.device)
                mask.scatter_(1, topk_idx, True)
            soft_w = F.softmax(scores.detach() / self.sparse_patch_temperature, dim=-1)

            ao_fusion = None
            queries = a_query

            # 选择仅通过 key mask 生效：非选中 patch 的 attn 分数置 -1e9，
            # 数学上等价于 gather 出被选 patch 后再 attend（且变长 k 无需 padding）
            key_mask = mask.unsqueeze(1)  # [B, 1, N] → MHA 内广播为 [B,1,1,N]
            evidence, attn_a = self.a_attn(queries, img_feat, img_feat, mask=key_mask)
            evidence = evidence.squeeze(1)  # [B, C]

            # --- Auxiliary object prediction (self-consistency on selected patches) ---
            # o_query.detach() 防止 aux loss 和主 loss 对 o_query 梯度冲突
            aux_o_feat, _ = self.o_attn(o_query.detach(), img_feat, img_feat, mask=key_mask)
            aux_o_feat = aux_o_feat.squeeze(1)   # [B, C]
            aux_o = self.o_head(aux_o_feat)       # [B, C]

            if self.n_layers > 1:
                gs = self._perlayer_score_stats(scores, mask)
            else:
                gs = {}
            if self.patch_select_mode == "threshold":
                gs.update(dict(
                    k_mean=round(k_sel.float().mean().item(), 2),
                    k_min=int(k_sel.min().item()),
                    k_max=int(k_sel.max().item()),
                    degen=round(degenerate.float().mean().item(), 3),
                ))

            result = {
                "output_v": self._build_output([evidence], o_feat, img_cls, img_cls),
                "patch_masks": torch.stack([mask], 1),
                "soft_weights": torch.stack([soft_w], 1),
                "ao_fusion_mean": ao_fusion.detach().mean().item() if (verbose and ao_fusion is not None) else None,
                "ao_fusion_std": ao_fusion.detach().std().item() if (verbose and ao_fusion is not None) else None,
                "gate_stats": [gs] if not verbose else None,
                "img_feat": img_feat,
                "img_cls": img_cls,
                "selector_scores": scores,
                "attn_a": attn_a,
                "aux_o": aux_o,
                "layer_indices": self.layer_indices,
            }

            # --- 导出 per-layer patch / score，供记忆库使用 ---
            # mask 是「末层 49 维平铺 12 层」，各层位置相同；记忆库需要每层
            # 独立的 patch，因此这里导出未平铺的 per-layer 分数与特征，
            # 由 engine 逐层 top-K（不能复用上面的 mask）。
            if return_mb_data:
                with torch.no_grad():
                    # 属性分数：直接复用主前向那次已加 key mask 的 a_attn。
                    # 旧实现重跑一次不加 mask 的 a_attn，入库的 patch 与模型
                    # 实际用于判别的 patch 不是同一批（S15）。mask 外位置在
                    # softmax 里被置 -1e9，权重精确为 0，不会污染 top-K。
                    attr_scores = attn_a.mean(1).squeeze(1)  # [B, N]
                    # 物体分数：o_attn 的全图权重，上面的 scores 就是它
                    obj_scores = scores
                    D = img_feat.shape[-1]
                    result["per_layer_attr_scores"] = attr_scores.view(
                        B, self.n_layers, n_per_layer
                    )
                    result["per_layer_obj_scores"] = obj_scores.view(
                        B, self.n_layers, n_per_layer
                    )
                    result["per_layer_patches"] = img_feat.view(
                        B, self.n_layers, n_per_layer, D
                    )
                    result["mb_layer_indices"] = list(self.layer_indices)
        else:
            raise NotImplementedError("Multi-round forward is not implemented in this snippet.")
            # state, masks, round_feats, soft_weights_list, gate_stats_list, r0_scores = self._decode_evidence(
            #     img_cls, img_feat, o_feat, a_query
            # )

            # result = {
            #     "output_v": self._build_output(round_feats, o_feat, state, img_cls),
            #     "patch_masks": torch.stack(masks, 1),
            #     "soft_weights": torch.stack(soft_weights_list, 1) if soft_weights_list[0] is not None else None,
            #     "gate_stats": gate_stats_list,
            #     "img_feat": img_feat,
            #     "img_cls": img_cls,
            #     "selector_scores": r0_scores,
            #     "layer_indices": self.layer_indices,
            # }

        # --- 反事实前向（仅训练时 + LRPM 启用 + rounds>1） ---
        # if p_o is not None and self.training and self.rounds > 1 and self.cfg.get("use_counterfactual_loss", False):
        #     # 为每个样本随机选一个不同类的 o_query，保证反事实损失稳定
        #     obj_label = batch["obj_label"].to(p_o.device)
        #     perm = torch.zeros(B, dtype=torch.long, device=p_o.device)
        #     for i in range(B):
        #         diff_idx = (obj_label != obj_label[i]).nonzero(as_tuple=True)[0]
        #         if len(diff_idx) > 0:
        #             perm[i] = diff_idx[torch.randint(0, len(diff_idx), (1,), device=p_o.device)]
        #         else:
        #             perm[i] = i  # fallback: batch 内全是同一类
        #     p_o_cf = p_o[perm]  # [B, 1, C]

        #     o_feat_cf, _ = self.o_attn(p_o_cf, img_feat, img_feat)
        #     o_feat_cf = o_feat_cf.squeeze(1)

        #     state_cf, _, round_feats_cf, _, _, _ = self._decode_evidence(
        #         img_cls, img_feat, o_feat_cf, a_query
        #     )

        #     result["output_v_cf"] = self._build_output(
        #         round_feats_cf, o_feat_cf, state_cf, img_cls
        #     )
        #     result["cf_perm"] = perm
        #     result["obj_label"] = batch["obj_label"]

        if return_attention:
            result.update({
                "attention": {"object": attn_o, "attribute": []},
                "img_feat": img_feat,
                "img_paths": batch.get("image_paths", []),
            })

        vocab_text = self.backbone.get_vocab_text_features(self.current_epoch)
        if vocab_text is not None:
            result["vocab_t_a"], result["vocab_t_o"], result["vocab_t_c"] = vocab_text
        return result
