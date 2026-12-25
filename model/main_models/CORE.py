import torch
from torch import nn

from model.clip import CLIP2
from model.attention import MultiHeadAttention
from model.sparse_patch import last_layer_threshold_mask
from model.FFN import PredictHead, SafeBatchNorm1d


class CORE(nn.Module):
    """Conditional Object-guided Residual Evidence for closed-world CZSL.

    It does not predict auxiliary attributes.  The object query retrieves the
    object evidence; its cross-attention scores choose the attribute patches
    with a last-layer threshold rule, and the attribute query reads only those
    patches.
    """
    def __init__(self, cfg):
        super().__init__()
        self.dim = cfg.dim
        self.current_epoch = -1
        self.layer_indices = cfg.get("layer_indices", [-1])
        self.n_layers = len(self.layer_indices)  # for per-layer score diagnostics
        # "stage1" 时才计算 aux_o（Stage 1 的物体自洽损失）；由 train.py 设置
        self.current_stage = "stage2"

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
            attr_dropout=cfg.get("attr_dropout", 0.0),
            text_encoder_checkpoint=cfg.get("text_encoder_checkpoint", False),
        )
        num_vit_layers = self.backbone.num_layers
        bad = [i for i in self.layer_indices
               if not (-num_vit_layers <= i < num_vit_layers)]
        if bad:
            raise ValueError(
                f"layer_indices out of range for {num_vit_layers} ViT layers: {bad}")
        # 正负索引可能指向同一层（如 0 与 -12），去重后仍需与 n_layers 一致，
        # 否则多尺度拼接的 patch 数无法按层整除。
        resolved = [i % num_vit_layers for i in self.layer_indices]
        if len(set(resolved)) != len(resolved):
            raise ValueError(
                f"layer_indices resolve to duplicate ViT layers: {self.layer_indices}")

        self.o_query = nn.Parameter(torch.randn(1, 1, self.dim) * .02)
        self.a_query = nn.Parameter(torch.randn(1, 1, self.dim) * .02)

        self.o_attn = MultiHeadAttention(self.dim, cfg.n_heads, cfg.dropout)
        self.a_attn = MultiHeadAttention(self.dim, cfg.n_heads, cfg.dropout)

        # patch 选择：末层 logit 的 min-max 归一化阈值动态定 k，
        # k = clamp(count(s' > threshold), k_min, ceil(n * k_max_ratio))；
        # 值域退化（range < eps * mean|s|）时 k = k_max。
        self.threshold_score = cfg.get("threshold_score", 0.5)
        self.threshold_k_min = cfg.get("threshold_k_min", 5)
        self.threshold_k_max_ratio = cfg.get("threshold_k_max_ratio", 0.5)
        self.threshold_degenerate_eps = cfg.get("threshold_degenerate_eps", 1e-3)

        # 记忆库描述子：
        # - decouple_mode: patch 存库前先过对应分支自己的 value/output 投影，
        #   使同一 patch 在 attr / obj 两个库里是不同向量（解耦）；
        #   "none" 保持旧行为，"value" 只用 V，"evidence" 用 linear(V(.))。
        # - image_center: 每张图、每一层减去该层全部 patch 的均值，去掉
        #   图像级偏移，使 bank 距离不被图像差异主导。
        self.mb_decouple_mode = cfg.get("memory_bank_decouple_mode", "evidence")
        if self.mb_decouple_mode not in ("none", "value", "evidence"):
            raise ValueError(
                "memory_bank_decouple_mode must be none|value|evidence, "
                f"got {self.mb_decouple_mode!r}"
            )
        self.mb_image_center = bool(cfg.get("memory_bank_image_center", True))

        self.a_head = PredictHead(
            self.dim,
            hidden_mult=cfg.get("head_hidden_mult", 2),
            dropout=cfg.get("head_dropout", 0.2),
        )
        self.o_head = PredictHead(
            self.dim,
            hidden_mult=cfg.get("head_hidden_mult", 2),
            dropout=cfg.get("head_dropout", 0.2),
        )
        c_hidden = self.dim * cfg.get("c_head_hidden_mult", 4)
        self.c_head = nn.Sequential(
            nn.Linear(self.dim * 2, c_hidden),
            SafeBatchNorm1d(c_hidden),
            nn.ReLU(),
            nn.Dropout(p=cfg.get("c_head_dropout", 0.2)),
            nn.Linear(c_hidden, self.dim),
        )

    def load_stage1_pretrained(self, ckpt_path):
        """Load Stage-1 pretrained weights for o_attn, o_head, and o_query.

        Only loads parameters whose names exist in both the checkpoint and the
        current model, leaving other parameters (backbone, a_attn, a_head, etc.)
        at their initialized values.  Retired keys from older checkpoints are
        dropped rather than raising.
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
        """Per-layer score statistics as a **device tensor** (no host sync).

        Returns: [4, L] float32 = (mean, std, k_frac, focus).
        Returned as a device tensor; the engine calls ``.cpu().tolist()`` only
        on logging steps — avoids ~4*L ``.item()`` GPU->host syncs per step.
        """
        n_patches_per_layer = mask.shape[1] // self.n_layers  # 49 for ViT-B/32
        scores_l = scores.detach().float().view(-1, self.n_layers, n_patches_per_layer)
        layer_mean = scores_l.mean(-1).mean(0)          # [L]
        layer_std = scores_l.std(-1).mean(0)            # [L]
        # mask 是「末层 n 维平铺到所有层」，各层选中数相同；分母应为每层 patch 数，
        # 用 mask 总和会得到恒定的 1/L。
        layer_k = mask.float().view(-1, self.n_layers, n_patches_per_layer).sum(-1)
        layer_k_frac = (layer_k / float(n_patches_per_layer)).mean(0)
        # Cross-layer normalized score mass: softmax over layers
        # → shows which layer the model focuses on (sums to 1 across layers)
        layer_focus = scores_l.sum(-1).softmax(-1).mean(0)  # [L]
        return torch.stack([layer_mean, layer_std, layer_k_frac, layer_focus], 0)

    def _build_output(self, evidence, o_feat):
        """Build the [B, 3, C] output tensor from evidence / object features."""
        a = self.a_head(evidence)
        o = self.o_head(o_feat)

        c_feat = torch.cat([a, o], dim=-1)
        c_feat = c_feat / c_feat.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        epsilon = self.c_head(c_feat)
        return torch.stack([a, o, epsilon], 1)

    def _branch_value(self, attn: MultiHeadAttention,
                      patches: torch.Tensor) -> torch.Tensor:
        """Per-token branch value projection ``V(x)`` (no head split needed).

        Goes through the ``nn.Linear`` module itself so the descriptor path can
        never diverge from the parameterisation the branch actually trains
        (e.g. if ``V`` later gains a LoRA / adapter wrapper).
        """
        return attn.V(patches)

    def _branch_evidence(self, attn: MultiHeadAttention,
                         patches: torch.Tensor) -> torch.Tensor:
        """Per-token branch evidence: ``linear(V(x))`` (value + output proj).

        ``MultiHeadAttention`` computes ``linear(V(x))``; the head split is a
        permutation and the output ``linear`` acts token-wise, so this map is
        exactly the space a branch's attention-pooled feature lives in:
        ``sum_i alpha_i · linear(V(x_i)) == linear(sum_i alpha_i · V(x_i))``.

        ``V`` and ``linear`` are trained by the branch's own classification
        loss (``la`` for ``a_attn``, ``lo`` for ``o_attn``) through the pooled
        ``evidence`` / ``o_feat`` path.  The descriptor export below runs under
        ``no_grad``, i.e. it only *reads* those parameters; it must not and
        does not need to add a second gradient path.
        """
        return attn.linear(self._branch_value(attn, patches))

    def _decouple_patches(self, patches: torch.Tensor) -> tuple:
        """Map raw patch tokens into the two branch descriptor spaces.

        Args:
            patches: [B, L*N, D]  CLIP patch tokens stacked over layers.

        Returns:
            (attr_desc, obj_desc): [B, L*N, D] each.  The same patch becomes two
            different vectors, because the projections belong to two branches
            trained by two different losses.
        """
        if self.mb_decouple_mode == "none":
            return patches, patches
        if self.mb_decouple_mode == "value":
            return (self._branch_value(self.a_attn, patches),
                    self._branch_value(self.o_attn, patches))
        return (self._branch_evidence(self.a_attn, patches),
                self._branch_evidence(self.o_attn, patches))

    def _center_per_layer(self, desc: torch.Tensor) -> torch.Tensor:
        """Subtract the per-image, per-layer patch mean (image nuisance).

        A per-image appearance offset (lighting / scene / style) is shared by
        every patch of that image, so it survives global whitening and makes
        the bank distance track image difference instead of semantics.  The
        mean here is taken over *all* patch tokens of the layer (not only the
        selected ones) and is a fixed, permutation-invariant quantity, so the
        top-K selection is unchanged by it.

        Numerics / device safety:
          * ``reshape`` (not ``view``) so a non-contiguous slice of the
            backbone output (e.g. single-layer ``x_nld[:, 1:, :]``) can never
            fail on a different memory layout / device.
          * The subtraction is done in float32: under AMP the descriptors can
            be fp16/bf16, where the residual after subtracting a ~O(1) mean is
            small and loses most of its mantissa ("device-dependent" results).
          * The mean is strictly per-image and per-layer, so it does not
            depend on the batch size — a batch of 1 gives the exact same
            descriptor as the same image inside a larger batch.
        """
        B, T, D = desc.shape
        x = desc.reshape(B, self.n_layers, -1, D).to(torch.float32)
        x = x - x.mean(dim=2, keepdim=True, dtype=torch.float32)
        return x.reshape(B, T, D).contiguous()

    def memory_bank_descriptors(self, img_feat: torch.Tensor) -> tuple:
        """Build the descriptors stored in / queried against the memory banks.

        Called under ``no_grad`` by the engine.  The pipeline is shared by the
        write and the query path, so the bank always compares like with like:

            raw patch -> branch projection -> per-image layer centering

        Returns:
            (attr_desc, obj_desc): [B, L*N, D], float32（AMP 下 img_feat 可能是
            fp16，逐图中心化的残差量级小，先升精度再减均值；同时关掉当前设备
            的 autocast，防止分支投影的 matmul 被压回 fp16/bf16 引入量化损失）。
            autocast 按 ``img_feat.device.type`` 关闭，而不是写死 "cuda"：
            在 CPU / 其它设备上调试时同一段代码也必须得到 fp32 描述子。
        """
        device_type = img_feat.device.type
        if device_type in ("cuda", "cpu", "xpu"):
            autocast_ctx = torch.autocast(device_type=device_type, enabled=False)
        else:
            autocast_ctx = torch.autocast(device_type="cuda", enabled=False)
        # no_grad + autocast-off：描述子只供 bank 统计，不需要梯度/半精度。
        with autocast_ctx, torch.no_grad():
            img_feat = img_feat.to(torch.float32)
            attr_desc, obj_desc = self._decouple_patches(img_feat)
            # 分支投影若仍在低精度（例如设备不支持 autocast 关闭），这里
            # 再强制升回 fp32 再做中心化。
            attr_desc = attr_desc.to(torch.float32)
            obj_desc = obj_desc.to(torch.float32)
            if self.mb_image_center:
                attr_desc = self._center_per_layer(attr_desc)
                obj_desc = self._center_per_layer(obj_desc)
        return attr_desc, obj_desc

    def forward(self, batch, return_mb_data=False):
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

        # === 使用 o_attn 权重替代 selector 进行 patch 选择 ===
        # attn_o: [B, H, 1, N_H] → pool over heads → [B, N]（softmax 前的 logits）
        scores = attn_o.mean(1).squeeze(1)
        N = scores.shape[-1]
        n_per_layer = N // self.n_layers

        mask, k_sel, degenerate = last_layer_threshold_mask(
            scores, n_per_layer,
            threshold=self.threshold_score,
            k_min=self.threshold_k_min,
            k_max_ratio=self.threshold_k_max_ratio,
            degenerate_eps=self.threshold_degenerate_eps,
        )

        # 选择仅通过 key mask 生效：非选中 patch 的 attn 分数置为 dtype 下界
        # （Attention 内部按 scores.dtype 取 finfo.min），
        # 数学上等价于 gather 出被选 patch 后再 attend（且变长 k 无需 padding）
        key_mask = mask.unsqueeze(1)  # [B, 1, N] → MHA 内广播为 [B,1,1,N]
        evidence, attn_a = self.a_attn(a_query, img_feat, img_feat, mask=key_mask)
        evidence = evidence.squeeze(1)  # [B, C]

        # 诊断统计：保留为设备张量，不在 forward 内做 .item()（每步 40+ 次
        # GPU->host 同步），仅在日志步由引擎一次性提取。
        #   layer_stats: [4, L] float32 (mean, std, k_frac, focus) 或 None
        #   k_stats:     [4]    float32 (k_mean, k_min, k_max, degen)
        layer_stats = None
        if self.n_layers > 1:
            layer_stats = self._perlayer_score_stats(scores, mask)
        kf = k_sel.float()
        k_stats = torch.stack([
            kf.mean(), kf.min(), kf.max(), degenerate.float().mean(),
        ])

        result = {
            "output_v": self._build_output(evidence, o_feat),
            "patch_masks": mask.unsqueeze(1),   # [B, 1, N]
            "layer_stats": layer_stats,
            "k_stats": k_stats,
            "img_cls": img_cls,
            "selector_scores": scores,
            "attn_a": attn_a,
        }
        if self.current_stage == "stage1":
            # Auxiliary object prediction (self-consistency on selected patches).
            # o_query.detach() 防止 aux loss 和主 loss 对 o_query 梯度冲突。
            aux_o_feat, _ = self.o_attn(
                o_query.detach(), img_feat, img_feat, mask=key_mask)
            result["aux_o"] = self.o_head(aux_o_feat.squeeze(1))  # [B, C]

        # --- 导出 per-layer patch / score，供记忆库使用 ---
        # mask 是「末层 49 维平铺 12 层」，各层位置相同；记忆库需要每层
        # 独立的 patch，因此这里导出未平铺的 per-layer 分数与特征，
        # 由 engine 逐层 top-K（不能复用上面的 mask）。
        if return_mb_data:
            with torch.no_grad():
                # 属性分数：直接复用主前向那次已加 key mask 的 a_attn。
                # 旧实现重跑一次不加 mask 的 a_attn，入库的 patch 与模型
                # 实际用于判别的 patch 不是同一批（S15）。mask 外位置在
                # softmax 里被置为 dtype 下界，权重精确为 0，不会污染 top-K。
                attr_scores = attn_a.mean(1).squeeze(1)  # [B, N]
                # 物体分数：o_attn 的全图权重，上面的 scores 就是它
                obj_scores = scores
                D = img_feat.shape[-1]
                # 描述子：先解耦到各分支空间，再逐图逐层中心化。
                # 同一 patch 因此以两个不同向量分别进入两个 bank。
                attr_desc, obj_desc = self.memory_bank_descriptors(img_feat)
                result["per_layer_attr_scores"] = attr_scores.view(
                    B, self.n_layers, n_per_layer
                )
                result["per_layer_obj_scores"] = obj_scores.view(
                    B, self.n_layers, n_per_layer
                )
                # 原始 patch（保持旧语义，供兼容/诊断）；两个分支描述子分开。
                result["per_layer_patches"] = img_feat.view(
                    B, self.n_layers, n_per_layer, D
                )
                result["per_layer_attr_patches"] = attr_desc.view(
                    B, self.n_layers, n_per_layer, D
                )
                result["per_layer_obj_patches"] = obj_desc.view(
                    B, self.n_layers, n_per_layer, D
                )

        vocab_text = self.backbone.get_vocab_text_features(self.current_epoch)
        if vocab_text is not None:
            result["vocab_t_a"], result["vocab_t_o"], result["vocab_t_c"] = vocab_text
        return result
