import math
import time

import torch
import torch.utils.checkpoint
from torch import nn
import torch.nn.functional as F
from tqdm import tqdm

from clip_modules.clip_model import load_clip
from clip_modules.tokenization_clip import SimpleTokenizer
from clip_modules.text_encoder import CustomTextEncoder


class LRPM(nn.Module):
    """Low-Rank Primitive Modulator (SPDQ, Jiang et al., IEEE TMM 2025).

    Generates instance-aware attribute and object prompts from image features
    using a shared down-projection and separate up-projections with dynamic
    per-sample scaling.

    Parameters
    ----------
    d_model: Feature dimension of the ViT backbone.
    bottleneck: Low-rank bottleneck dimension (d' in the paper).
    dropout: Dropout rate applied after the non-linearity.
    adapter_scalar: Scalar multiplier on the residual ΔX.
    """

    def __init__(self, d_model, bottleneck, dropout=0.0, adapter_scalar=0.1):
        super().__init__()
        self.d_model = d_model
        self.bottleneck = bottleneck

        # Shared down-projection  W_dn  (Eq. 6)
        self.down_proj = nn.Linear(d_model, bottleneck)
        # Separate up-projections  W_up^a, W_up^o  (Eq. 6)
        self.up_proj_a = nn.Linear(bottleneck, d_model)
        self.up_proj_o = nn.Linear(bottleneck, d_model)
        self.dropout = dropout
        self.adapter_scalar = float(adapter_scalar)

        # Learnable attention pooling (SPDQ-style dap_downsample, but L-agnostic)
        self.pool_norm_a = nn.LayerNorm(d_model)
        self.pool_norm_o = nn.LayerNorm(d_model)
        self.pool_attn_a = nn.Linear(d_model, 1)
        self.pool_attn_o = nn.Linear(d_model, 1)

        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.kaiming_uniform_(self.down_proj.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up_proj_a.weight)
        nn.init.zeros_(self.up_proj_o.weight)
        nn.init.zeros_(self.down_proj.bias)
        nn.init.zeros_(self.up_proj_a.bias)
        nn.init.zeros_(self.up_proj_o.bias)
        # Zero-init attention pooling → softmax gives uniform weights = mean pooling
        nn.init.zeros_(self.pool_attn_a.weight)
        nn.init.zeros_(self.pool_attn_a.bias)
        nn.init.zeros_(self.pool_attn_o.weight)
        nn.init.zeros_(self.pool_attn_o.bias)

    def forward(self, x):
        """
        Args:
            x: [L, B, C]  LND-format tokens (cls + patches) from a ViT layer.

        Returns:
            delta_x: [L, B, C]  adaptive feature residual (Eq. 7).
            p_a:     [B, 1, C]  instance-aware attribute prompt (Eq. 9).
            p_o:     [B, 1, C]  instance-aware object prompt (Eq. 9).
            f_a:     [B, 1, C]  raw pooled attribute feature (pre-gamma/beta),
                                used for layer-cumulative prompt accumulation.
            f_o:     [B, 1, C]  raw pooled object feature (pre-gamma/beta).
        """
        x_nld = x.permute(1, 0, 2)  # [B, L, C]

        # Shared low-rank bottleneck
        down = self.down_proj(x_nld)
        # down = F.relu(down)
        down = F.dropout(down, p=self.dropout, training=self.training)

        # Separate up-projections with token isolation:
        # attr branch excludes p_o (pos 1), obj branch excludes p_a (pos 0).
        # This prevents cross-contamination through the shared bottleneck,
        # complementing the SA-level p_a⟂p_o mask in encode_image.
        delta_a = self.up_proj_a(down)   # [B, L, C]
        delta_o = self.up_proj_o(down)   # [B, L, C]

        # Dynamic scaling is fixed at 0.5 per branch (Eq. 7-8)
        delta_x = 0.5 * (delta_a + delta_o) * self.adapter_scalar

        # Instance-aware prompts via learnable attention pooling (SPDQ-style)  (Eq. 9)
        # delta_a, delta_o: [B, L, C]
        attn_a = self.pool_attn_a(self.pool_norm_a(delta_a))  # [B, L, 1]
        attn_a = F.softmax(attn_a, dim=1)                      # attend over spatial dim
        f_a = (delta_a * attn_a).sum(dim=1, keepdim=True)      # [B, 1, C]

        attn_o = self.pool_attn_o(self.pool_norm_o(delta_o))  # [B, L, 1]
        attn_o = F.softmax(attn_o, dim=1)
        f_o = (delta_o * attn_o).sum(dim=1, keepdim=True)      # [B, 1, C]

        # Back to LND
        delta_x = delta_x.permute(1, 0, 2)
        return delta_x, f_a, f_o


class Adapter(nn.Module):
    # Reference: https://github.com/ShoufaChen/AdaptFormer
    def __init__(self,
                 d_model=None,
                 bottleneck=None,
                 dropout=0.0,
                 init_option="lora",
                 adapter_scalar="0.1",
                 adapter_layernorm_option="none"):
        super().__init__()
        self.n_embd = d_model
        self.down_size = bottleneck

        self.adapter_layernorm_option = adapter_layernorm_option

        self.adapter_layer_norm_before = None
        if adapter_layernorm_option == "in" or adapter_layernorm_option == "out":
            self.adapter_layer_norm_before = nn.LayerNorm(self.n_embd)

        if adapter_scalar == "learnable_scalar":
            self.scale = nn.Parameter(torch.ones(1))
        else:
            self.scale = float(adapter_scalar)

        self.down_proj = nn.Linear(self.n_embd, self.down_size)
        self.non_linear_func = nn.ReLU()
        self.up_proj = nn.Linear(self.down_size, self.n_embd)

        self.dropout = dropout
        self.init_option = init_option

        self._reset_parameters()

    def _reset_parameters(self):
        if self.init_option == "bert":
            raise NotImplementedError
        elif self.init_option == "lora":
            with torch.no_grad():
                nn.init.kaiming_uniform_(self.down_proj.weight, a=math.sqrt(5))
                nn.init.zeros_(self.up_proj.weight)
                nn.init.zeros_(self.down_proj.bias)
                nn.init.zeros_(self.up_proj.bias)

    def forward(self, x, add_residual=True, residual=None):
        residual = x if residual is None else residual
        if self.adapter_layernorm_option == 'in':
            x = self.adapter_layer_norm_before(x)

        down = self.down_proj(x)
        down = self.non_linear_func(down)
        down = nn.functional.dropout(down, p=self.dropout, training=self.training)
        up = self.up_proj(down)

        up = up * self.scale

        if self.adapter_layernorm_option == 'out':
            up = self.adapter_layer_norm_before(up)

        if add_residual:
            output = up + residual
        else:
            output = up

        return output


class LoRALinear(nn.Module):
    """LoRA (Low-Rank Adaptation) 对线性投影施加低秩增量.

    W' = W + (alpha / r) * B @ A,    A ∈ R^{r×in}, B ∈ R^{out×r}

    A 使用 kaiming_uniform_ 初始化, B 用零初始化，
    使得训练开始时 LoRA 增量为零，不破坏原始输出。
    """
    def __init__(self, in_features: int, out_features: int, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank

        self.lora_A = nn.Linear(in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, out_features, bias=False)

        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x: torch.Tensor, frozen_weight: torch.Tensor, frozen_bias: torch.Tensor = None):
        """x: (*, in_features), frozen_weight: (out_features, in_features)"""
        result = F.linear(x, frozen_weight, frozen_bias)
        lora_delta = self.lora_B(self.lora_A(x)) * self.scaling
        return result + lora_delta


class PromptTuner(nn.Module):
    """WARM-CAT 文本侧的 CoOp 式 prompt 微调：
    可学习的三类 context 向量（a_ctx/o_ctx/c_ctx）+ 属性/对象词嵌入 soft_a_o。
    文本 transformer 主干保持冻结，只有这里注册的参数参与训练。
    """
    def __init__(self, clip, tokenizer, dtype):
        super().__init__()
        # 不把 clip 注册为子模块，避免 named_parameters 混入冻结的 clip 参数
        object.__setattr__(self, "clip", clip)
        object.__setattr__(self, "tokenizer", tokenizer)
        self.dtype = dtype
        self.ctx_init = ["a photo of ", "a photo of ", "a photo of "]
        self.n_ctx = [len(ctx.split()) for ctx in self.ctx_init]
        self.initialized = False

    @torch.no_grad()
    def init_params(self, t_a, t_o):
        device = self.clip.token_embedding.weight.device
        prompt = self.tokenizer(self.ctx_init, context_length=8).to(device)
        embedding = self.clip.token_embedding(prompt)
        a_ctx = embedding[1, 1 : 1 + self.n_ctx[1], :].clone()
        o_ctx = embedding[2, 1 : 1 + self.n_ctx[2], :].clone()
        c_ctx = embedding[0, 1 : 1 + self.n_ctx[0], :].clone()

        tokenized = torch.cat(
            [self.tokenizer(tok, context_length=8) for tok in t_a + t_o]
        ).to(device)
        orig_embedding = self.clip.token_embedding(tokenized)
        soft_a_o = torch.zeros(
            (len(t_a) + len(t_o), orig_embedding.size(-1)),
            device=device,
            dtype=orig_embedding.dtype,
        )
        for idx, rep in enumerate(orig_embedding):
            eos_idx = tokenized[idx].argmax()
            soft_a_o[idx, :] = torch.mean(rep[1:eos_idx, :], axis=0)

        self.soft_a_o = nn.Parameter(soft_a_o.to(self.dtype))
        self.a_ctx = nn.Parameter(a_ctx.to(self.dtype))
        self.o_ctx = nn.Parameter(o_ctx.to(self.dtype))
        self.c_ctx = nn.Parameter(c_ctx.to(self.dtype))
        # no_grad 内创建的 Parameter 默认 requires_grad=False，需要显式打开
        self.soft_a_o.requires_grad_(True)
        self.a_ctx.requires_grad_(True)
        self.o_ctx.requires_grad_(True)
        self.c_ctx.requires_grad_(True)
        self.initialized = True

    def forward(self, t_a, t_o):
        if not self.initialized:
            self.init_params(t_a, t_o)
        return self.soft_a_o, self.a_ctx, self.o_ctx, self.c_ctx


class CLIP2(nn.Module):
    def __init__(
        self, 
        clip_arch="ViT-B/32", 
        context_length=8,
        layer_indices=None,
        visual_finetune_method="none",
        text_finetune_method="none",
        finetune_layers=0,
        adapter_dim=64,
        adapter_dropout=0.1,
        adapter_scalar=1.0,
        lora_rank=8,
        lora_alpha=16.0,
        vocab_text_chunk_size=1024,
        use_prompt_amp=False,
        prompt_amp_dtype="float16",
        prompt_progress=True,
        attr_dropout=0.0,
        text_encoder_checkpoint=False,
    ):
        super().__init__()
        self.clip = load_clip(name=clip_arch, context_length=context_length)
        if hasattr(self.clip, 'logit_scale') and self.clip.logit_scale.dim() == 0:
            self.clip.logit_scale = nn.Parameter(self.clip.logit_scale.detach().view(1))

        self.tokenizer = SimpleTokenizer()
        self.dtype = self.clip.dtype
        self.text_encoder = CustomTextEncoder(self.clip, self.tokenizer, self.dtype)

        self.prompt_template = ["a photo of x x", "a photo of x", "a photo of x"]

        # 需要提取特征的 transformer 层索引
        # 默认 [-1] 即最后一层（向后兼容）
        # 例如 [4, 8, -1] 表示提取第 4、8 和最后一层的特征
        if layer_indices is None:
            layer_indices = [-1]
        self.layer_indices = layer_indices
        self.num_layers = len(list(self.clip.visual.transformer.resblocks))
        self.embed_dim = self.clip.visual.transformer.width

        # 统一视觉微调方式: "none" | "partial" | "adapter" | "lora"
        self.visual_finetune_method = visual_finetune_method.lower()
        if self.visual_finetune_method not in ("none", "partial", "adapter", "lora", "lrpm"):
            raise ValueError(
                f"Unknown visual_finetune_method={visual_finetune_method!r}, expected one of "
                "('none', 'partial', 'adapter', 'lora', 'lrpm')"
            )
        if self.visual_finetune_method == "partial" and finetune_layers <= 0:
            raise ValueError(
                "visual_finetune_method='partial' requires finetune_layers >= 1"
            )
        self.finetune_layers = finetune_layers
        # self.use_adapter = self.visual_finetune_method == "adapter"
        # self.use_lora = self.visual_finetune_method == "lora"
        # self.use_lrpm = self.visual_finetune_method == "lrpm"

        # 文本 prompt 微调方式: "none" | "prompt"
        self.text_finetune_method = text_finetune_method.lower()
        if self.text_finetune_method not in ("none", "prompt"):
            raise ValueError(
                f"Unknown text_finetune_method={text_finetune_method!r}, expected one of "
                "('none', 'prompt')"
            )
        self.prompt_tuner = None
        self._text_vocab = None
        # 评估期（参数冻结）按 epoch 缓存；训练期每 batch 重算，不缓存
        self._eval_vocab_text_cache = None
        self._eval_vocab_text_cache_epoch = None
        self.vocab_text_chunk_size = vocab_text_chunk_size
        # 训练期文本词表编码是否用梯度 checkpointing：前向不保留文本塔激活，
        # 反向按分块重算。ViT-L/14 文本塔（768 维）+ 全部 5592 个组合的
        # autograd 图可达 10+ GB，开启后峰值降到单分块级别。
        self.text_encoder_checkpoint = bool(text_encoder_checkpoint)

        # prompt 词表文本编码专用混合精度：只作用于 encode_vocab_text_features
        # 内部的文本塔前向，不影响视觉 backbone / decoder / 损失计算的 dtype
        self.use_prompt_amp = use_prompt_amp
        if prompt_amp_dtype == "float16":
            self.prompt_amp_dtype = torch.float16
        elif prompt_amp_dtype == "bfloat16":
            self.prompt_amp_dtype = torch.bfloat16
        else:
            raise ValueError(
                f"Unknown prompt_amp_dtype={prompt_amp_dtype!r}, expected one of "
                "('float16', 'bfloat16')"
            )
        self.prompt_progress = prompt_progress
        # 可学习词嵌入 soft_a_o 的 dropout（CIA-CZSL/Troika: 0.3）
        self.attr_dropout_rate = float(attr_dropout)
        self._prompt_last_log_time = 0.0
        
        # 冻结所有 CLIP 参数
        for p in self.parameters():
            p.requires_grad = False

        # Partial Fine-tuning: 解冻 ViT 最后 K 层
        if self.visual_finetune_method == "partial":
            start_layer = max(0, self.num_layers - finetune_layers)
            for i in range(start_layer, self.num_layers):
                for p in self.clip.visual.transformer.resblocks[i].parameters():
                    p.requires_grad = True

        # LoRA: 对 ViT 每层的 QKV 和 out_proj 施加低秩增量
        if self.visual_finetune_method == "lora":
            # 每层需要4个 LoRA 模块: q_proj, k_proj, v_proj, out_proj
            # 实际 CLIP 使用 in_proj_weight 合并了 QKV，但这里我们直接对
            # MultiheadAttention 的 in_proj 和 out_proj 应用 LoRA
            self.lora_modules = nn.ModuleList()
            for i in range(self.num_layers):
                attn = self.clip.visual.transformer.resblocks[i].attn
                # in_proj 是 Q+K+V 的合并投影，输入/输出维度都是 embed_dim * 3
                # 我们把它拆成3个独立 LoRA，更合理：
                self.lora_modules.append(LoRALinear(
                    self.embed_dim, self.embed_dim, 
                    rank=lora_rank, alpha=lora_alpha
                ))  # q_proj
                self.lora_modules.append(LoRALinear(
                    self.embed_dim, self.embed_dim, 
                    rank=lora_rank, alpha=lora_alpha
                ))  # k_proj  
                self.lora_modules.append(LoRALinear(
                    self.embed_dim, self.embed_dim, 
                    rank=lora_rank, alpha=lora_alpha
                ))  # v_proj
                self.lora_modules.append(LoRALinear(
                    self.embed_dim, self.embed_dim, 
                    rank=lora_rank, alpha=lora_alpha
                ))  # out_proj

        # Adapter 参数高效微调
        if self.visual_finetune_method == "adapter":
            adapter_num = 2 * self.num_layers  # MHA后 + FFN后，每层2个
            self.additional_visual_params = nn.ModuleList([
                Adapter(
                    d_model=self.clip.visual.transformer.width,
                    bottleneck=adapter_dim,
                    dropout=adapter_dropout,
                    adapter_scalar=adapter_scalar,
                ) for _ in range(adapter_num)
            ])

        # LRPM: 低秩原型调制器，每层一个 + 初始可学习 prompts（Eq. 10）
        if self.visual_finetune_method == "lrpm":
            self.lrpm_modules = nn.ModuleList([
                LRPM(
                    d_model=self.embed_dim,
                    bottleneck=adapter_dim,
                    dropout=adapter_dropout,
                    adapter_scalar=adapter_scalar,
                ) for _ in range(self.num_layers)
            ])
            # 初始 prompt tokens p^a_{-1}, p^o_{-1}，作为第一层 ViT 的输入
            # 用 small random 而非全零初始化：零值 token 经 QKV 带 bias 投影后
            # 会变成纯 bias 向量（非零），作为 attention sink 使所有 patch
            # feature 发生系统性偏移，导致 selector scores 变成全正/全负。
            self.init_p_a = nn.Parameter(torch.randn(1, 1, self.embed_dim) * 0.02)
            self.init_p_o = nn.Parameter(torch.randn(1, 1, self.embed_dim) * 0.02)
    
    def train(self, mode: bool=True):
        """
        冻结主干保持 eval，只让可训练模块（adapter/LoRA）或解冻的层进入训练模式。
        """
        super().train(mode)
        self.clip.eval()
        if self.visual_finetune_method == "partial" and mode:
            start_layer = max(0, self.num_layers - self.finetune_layers)
            for i in range(start_layer, self.num_layers):
                self.clip.visual.transformer.resblocks[i].train(True)
        return self

    def _lora_attention(self, i_block: int, x: torch.Tensor):
        """用 LoRA 增强的 MultiheadAttention.
        
        手动执行 Q/K/V 投影 + 注意力计算 + out_proj，
        在每个线性投影上叠加 LoRA 增量。
        
        Args:
            i_block: transformer block 索引
            x: [L, B, C] LND 格式
        Returns:
            attn_out: [L, B, C] LND 格式
        """
        block = self.clip.visual.transformer.resblocks[i_block]
        attn = block.attn
        lora_idx = i_block * 4  # 每层4个 LoRA

        L, B, C = x.shape

        # LN + Q/K/V 投影（带 LoRA）
        x_ln = block.ln_1(x)

        # 冻结权重分离 Q/K/V
        in_proj_weight = attn.in_proj_weight  # [3*C, C]
        in_proj_bias = attn.in_proj_bias      # [3*C]

        # Q 投影
        q_weight = in_proj_weight[:C, :]
        q_bias = in_proj_bias[:C] if in_proj_bias is not None else None
        q = self.lora_modules[lora_idx + 0](x_ln, q_weight, q_bias)  # [L, B, C]

        # K 投影
        k_weight = in_proj_weight[C:2*C, :]
        k_bias = in_proj_bias[C:2*C] if in_proj_bias is not None else None
        k = self.lora_modules[lora_idx + 1](x_ln, k_weight, k_bias)

        # V 投影
        v_weight = in_proj_weight[2*C:, :]
        v_bias = in_proj_bias[2*C:] if in_proj_bias is not None else None
        v = self.lora_modules[lora_idx + 2](x_ln, v_weight, v_bias)

        # 拆分为多头
        n_heads = attn.num_heads
        head_dim = C // n_heads
        q = q.reshape(L, B * n_heads, head_dim).permute(1, 0, 2)  # [B*n_heads, L, head_dim]
        k = k.reshape(L, B * n_heads, head_dim).permute(1, 0, 2)
        v = v.reshape(L, B * n_heads, head_dim).permute(1, 0, 2)

        # Scaled Dot-Product Attention
        scale = head_dim ** -0.5
        attn_weights = (q @ k.transpose(-2, -1)) * scale
        attn_weights = attn_weights.softmax(dim=-1)
        attn_out = attn_weights @ v  # [B*n_heads, L, head_dim]

        attn_out = attn_out.permute(1, 0, 2).reshape(L, B, C)  # [L, B, C]

        # out_proj（带 LoRA）
        out_weight = attn.out_proj.weight
        out_bias = attn.out_proj.bias
        attn_out = self.lora_modules[lora_idx + 3](attn_out, out_weight, out_bias)

        return attn_out

    def encode_image(self, x: torch.tensor, return_prompts: bool = False):
        x = self.clip.visual.conv1(x)  # shape = [*, width, grid, grid]
        x = x.reshape(x.shape[0], x.shape[1], -1)  # shape = [*, width, grid ** 2]
        x = x.permute(0, 2, 1)  # shape = [*, grid ** 2, width]
        x = torch.cat(
            [self.clip.visual.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device),
             x], dim=1)  # shape = [*, grid ** 2 + 1, width]
        x = x + self.clip.visual.positional_embedding.to(x.dtype)
        x = self.clip.visual.ln_pre(x)

        x = x.permute(1, 0, 2)  # NLD -> LND

        # 逐层前向，收集指定层的 patch tokens
        patch_tokens_list = []
        # LRPM prompts: 初始化为可学习 tokens p^a_{-1}, p^o_{-1}（论文 Eq. 10）
        p_a, p_o = None, None
        if self.visual_finetune_method == "lrpm":
            p_a = self.init_p_a.expand(x.shape[1], -1, -1)  # [B, 1, C]
            p_o = self.init_p_o.expand(x.shape[1], -1, -1)
        for i, block in enumerate(self.clip.visual.transformer.resblocks):
            if self.visual_finetune_method == "lora":
                # 使用 LoRA 增强的 attention
                residual = x
                x = self._lora_attention(i, x)
                x = x + residual
                # FFN（冻结，无 LoRA）
                x = x + block.mlp(block.ln_2(x))
            elif self.visual_finetune_method == "lrpm":
                # Plan B: SA → FFN on ALL tokens → LRPM on post-SA.
                # Prompts get FFN nonlinear refinement; LRPM sees post-SA
                # (SPDQ-style adapter position + preserved prompt chain).
                p_tokens = torch.cat([p_a.permute(1, 0, 2), p_o.permute(1, 0, 2)], dim=0)  # [2, B, C]
                x_with_prompts = torch.cat([p_tokens, x], dim=0)  # [2+L, B, C]

                # SA sublayer: prompts interact with patches via attention.
                # Mask out p_a↔p_o cross-attention to prevent Stage 2 disruption:
                # unfreezing init_p_a changes p_a's Q/K/V, which would otherwise
                # disturb p_o's post-SA representation through bidirectional attention.
                residual_sa = x_with_prompts
                x_ln = block.ln_1(x_with_prompts)  # [2+L, B, C]
                L = x_ln.shape[0]
                mask = torch.zeros(L, L, device=x.device, dtype=x_ln.dtype)
                mask[0, 1] = mask[1, 0] = float('-inf')  # p_a ⟂ p_o
                x_sa = block.attn(x_ln, x_ln, x_ln, need_weights=False, attn_mask=mask)[0]
                x_sa = x_sa + residual_sa  # [2+L, B, C]  (prompts + CLS + patches)

                # FFN sublayer on patches only (prompts replaced each layer)
                x_sa_patches = x_sa[2:]  # [L, B, C]
                residual_ffn = x_sa_patches
                x_ffn = block.mlp(block.ln_2(x_sa_patches))

                # LRPM on post-SA patches (SPDQ-style: adapter takes post-MHA features)
                lrpm_x, f_a, f_o = self.lrpm_modules[i](x_sa_patches)

                # Layer-cumulative prompt: p_n = (n-1)/n · p_{n-1} + 1/n · f_n
                # 等价于 p_L = (1/L) Σ_{l=1}^{L} f_l，保证最终 prompt 均匀包含每层信息
                n = i + 1  # 1-indexed layer index
                if i < self.num_layers - 1:           # 非末层：detach 阻断梯度
                    p_a = (n-1)/n * p_a.detach() + (1/n) * f_a.detach()
                    p_o = (n-1)/n * p_o.detach() + (1/n) * f_o.detach()
                else:                                  # 末层：f_a/f_o 正常回传梯度
                    p_a = (n-1)/n * p_a.detach() + (1/n) * f_a
                    p_o = (n-1)/n * p_o.detach() + (1/n) * f_o

                # Combine: FFN output + LRPM residual
                x = x_ffn + lrpm_x + residual_ffn  # [L, B, C]
            elif self.visual_finetune_method == "adapter":
                # MHA + Adapter
                adapt_x = self.additional_visual_params[i](x, add_residual=False)
                residual = x
                x = block.attention(block.ln_1(x))
                x = x + adapt_x + residual

                # FFN + Adapter
                i_adapter = i + self.num_layers
                adapt_x = self.additional_visual_params[i_adapter](x, add_residual=False)
                residual = x
                x = block.mlp(block.ln_2(x))
                x = x + adapt_x + residual
            else:
                x = block(x)

            if i in self.layer_indices or i - self.num_layers in self.layer_indices:
                # 取出 patch tokens（去掉 cls_token），恢复为 NLD
                x_nld = x.permute(1, 0, 2)  # LND -> NLD
                x_nld = self.clip.visual.ln_post(x_nld)
                if self.clip.visual.proj is not None:
                    x_nld = x_nld @ self.clip.visual.proj
                patch_tokens_list.append(x_nld[:, 1:, :])  # [B, N_patches, dim]

        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.clip.visual.ln_post(x)

        if self.clip.visual.proj is not None:
            x = x @ self.clip.visual.proj

        if len(patch_tokens_list) == 0:
            # 如果给定的 layer_indices 都是负数且绝对值超出 num_layers，回退到最后一层
            patch_feats = x[:, 1:, :]
        elif len(patch_tokens_list) == 1:
            patch_feats = patch_tokens_list[0]
        else:
            # 多尺度特征拼接：沿空间维度拼接 [B, num_layers * N_patches, dim]
            patch_feats = torch.cat(patch_tokens_list, dim=1)

        img_cls, patch_feats = x[:, 0, :], patch_feats
        if return_prompts and p_a is not None:
            # LRPM prompts live in the transformer width; project them to the
            # same space as img_cls / img_feat (ln_post + proj if present).
            p_a = self.clip.visual.ln_post(p_a)
            p_o = self.clip.visual.ln_post(p_o)
            if self.clip.visual.proj is not None:
                p_a = p_a @ self.clip.visual.proj
                p_o = p_o @ self.clip.visual.proj
        if return_prompts:
            return img_cls, patch_feats, p_a, p_o
        return img_cls, patch_feats

    def encode_text(self, token_ids, token_tensors=None, dtype=None):
        t, _ = self.text_encoder(token_ids, token_tensors, True, dtype=dtype)
        t = t / t.norm(dim=-1, keepdim=True)
        return t

    # ------------------------------------------------------------------ #
    #  Prefix-KV-shared text encoding (vocab text features optimization)
    # ------------------------------------------------------------------ #
    #  CLIP 文本塔是因果注意力：EOS 之后的 token 不影响 EOS 输出，且同一模板
    # 的前缀 token（[sot, ctx..., of]）对所有词表行完全相同。因此可以：
    #   1) 只计算到 EOS 为止（EOS 截断）；
    #   2) 前缀只前向一次（batch=1）并缓存各层 K/V，后缀批量前向时复用。
    #  数学上与原始全序列前向等价（因果掩码下 EOS 只依赖 <= EOS 的位置），
    #  数值误差 ~1e-6。
    def _text_block_forward(self, x, block, attn_mask,
                            prefix_k=None, prefix_v=None,
                            return_kv=False):
        """One CLIP text residual block on [B, L, C] layout.

        Mirrors ``ResidualAttentionBlock.forward`` (ln_1 -> MHA -> residual ->
        ln_2 -> MLP -> residual) with explicit projections + SDPA so the caller
        can inject cached prefix K/V and obtain this layer's K/V.
        """
        attn = block.attn
        B, L, C = x.shape
        H = attn.num_heads
        hd = C // H
        h = block.ln_1(x)
        qkv = F.linear(h, attn.in_proj_weight, attn.in_proj_bias)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(B, L, H, hd).transpose(1, 2)
        k = k.view(B, L, H, hd).transpose(1, 2)
        v = v.view(B, L, H, hd).transpose(1, 2)
        if prefix_k is not None:
            # 前缀缓存是 [1, H, P, hd]，后缀 batch 可能 > 1，按需 expand
            pk = prefix_k if prefix_k.shape[0] == B else prefix_k.expand(B, -1, -1, -1)
            pv = prefix_v if prefix_v.shape[0] == B else prefix_v.expand(B, -1, -1, -1)
            k_full = torch.cat([pk, k], dim=2)
            v_full = torch.cat([pv, v], dim=2)
        else:
            k_full, v_full = k, v
        mask = (attn_mask.to(device=q.device, dtype=q.dtype)
                if attn_mask is not None else None)
        out = F.scaled_dot_product_attention(q, k_full, v_full, attn_mask=mask)
        out = out.transpose(1, 2).reshape(B, L, C)
        out = F.linear(out, attn.out_proj.weight, attn.out_proj.bias)
        x = x + out
        x = x + block.mlp(block.ln_2(x))
        if return_kv:
            return x, k_full, v_full
        return x

    def _text_prefix_cache(self, prefix_x):
        """Forward the shared prefix once and cache per-layer (K, V).

        Args:
            prefix_x: [1, P, C] prefix token embeddings + positional embeddings.
        Returns:
            (k_cache, v_cache): lists of [1, H, P, hd] per layer.
        """
        blocks = self.clip.transformer.resblocks
        attn_mask = blocks[0].attn_mask
        P = prefix_x.shape[1]
        prefix_mask = attn_mask[:P, :P].to(prefix_x.dtype)
        px = prefix_x
        k_cache, v_cache = [], []
        for blk in blocks:
            px, k, v = self._text_block_forward(
                px, blk, prefix_mask, return_kv=True)
            k_cache.append(k)
            v_cache.append(v)
        return k_cache, v_cache

    def _text_suffix_forward(self, suffix_x, eos_in_suffix,
                             k_cache, v_cache, prefix_len):
        """Forward suffix rows against cached prefix KV; return EOS features.

        Args:
            suffix_x: [K, S, C] suffix token embeddings + positional embeddings.
            eos_in_suffix: 0-based EOS position inside the suffix.
            k_cache, v_cache: per-layer prefix K/V from ``_text_prefix_cache``.
            prefix_len: number of prefix tokens (P).
        Returns:
            [K, out_dim] L2-normalised EOS features (same as ``encode_text``).
        """
        blocks = self.clip.transformer.resblocks
        attn_mask = blocks[0].attn_mask
        S = suffix_x.shape[1]
        # Combined mask: suffix row i attends to all prefix tokens plus suffix
        # positions <= i.  The original causal mask slice has exactly these
        # values (rows P..P+S-1, cols 0..P+S-1).
        suffix_mask = attn_mask[prefix_len:prefix_len + S,
                                :prefix_len + S].to(suffix_x.dtype)
        sx = suffix_x
        for li, blk in enumerate(blocks):
            sx = self._text_block_forward(
                sx, blk, suffix_mask,
                prefix_k=k_cache[li], prefix_v=v_cache[li])
        sx = self.text_encoder.ln_final(sx)
        tf = sx[:, eos_in_suffix, :] @ self.text_encoder.text_projection
        return tf / tf.norm(dim=-1, keepdim=True)

    def _encode_vocab_text_shared(self, pair_idx, token_ids, soft_a_o,
                                  a_ctx, o_ctx, c_ctx, offset,
                                  prompt_dtype, amp_enabled,
                                  use_ckpt, chunk_size):
        """Encode (t_a, t_o, t_c) with shared prefix KV + EOS truncation.

        Semantics identical to ``construct_token_tensors`` + ``encode_text``
        for the 3 templates (comp / attr / obj), but each template prefix is
        forwarded once (1 row) and only tokens up to EOS are computed.
        """
        device = soft_a_o.device
        pair_idx = pair_idx.to(device)
        attr_idx, obj_idx = pair_idx[:, 0], pair_idx[:, 1]
        eff_dtype = self.dtype if prompt_dtype is None else prompt_dtype
        pos_all = self.text_encoder.positional_embedding.to(
            device=device, dtype=eff_dtype)
        emb = self.clip.token_embedding
        soft = soft_a_o.type(eff_dtype)

        def _build(template_idx, ctx, n_x, K, slot_values):
            """Build (prefix_emb [1,P,C], suffix_emb [K,S,C], eos_in_suffix).

            ``slot_values``: list of ``n_x`` tensors each [K, C], the per-row
            embeddings written into the ``x`` placeholder positions.
            """
            ids = token_ids[template_idx]
            eos = int(ids.argmax())
            seq_len = eos + 1  # 只算到 EOS（含）
            x_start = eos - n_x  # 第一个占位 x 的位置 = 前缀长度
            base = emb(ids[:seq_len].to(device)).type(eff_dtype)
            prefix = base[:x_start].clone()
            n_ctx = ctx.shape[0]
            prefix[1:1 + n_ctx] = ctx.type(eff_dtype)
            prefix = prefix.unsqueeze(0) + pos_all[:x_start].unsqueeze(0)
            base_suffix = base[x_start:seq_len]  # [S, C]
            S = base_suffix.shape[0]
            suffix = base_suffix.unsqueeze(0).expand(K, -1, -1).clone()
            for slot in range(n_x):
                suffix[:, slot] = slot_values[slot]
            suffix = suffix + pos_all[x_start:seq_len].unsqueeze(0)
            return prefix, suffix, S - 1

        # ---- t_a (attr): template "a photo of x" ----
        K_a = offset
        p_a, s_a, eos_a = _build(1, a_ctx, 1, K_a, [soft[:K_a]])
        ka, va = self._text_prefix_cache(p_a)
        t_a = self._text_suffix_forward(s_a, eos_a, ka, va, p_a.shape[1])

        # ---- t_o (obj): template "a photo of x" ----
        K_o = soft.shape[0] - offset
        p_o, s_o, eos_o = _build(2, o_ctx, 1, K_o, [soft[offset:]])
        ko, vo = self._text_prefix_cache(p_o)
        t_o = self._text_suffix_forward(s_o, eos_o, ko, vo, p_o.shape[1])

        # ---- t_c (comp): template "a photo of x x" ----
        K_p = len(pair_idx)
        p_c, s_c, eos_c = _build(
            0, c_ctx, 2, K_p,
            [soft[attr_idx], soft[obj_idx + offset]])
        kc, vc = self._text_prefix_cache(p_c)
        prefix_len = p_c.shape[1]

        def _run_chunk(t_chunk):
            if not use_ckpt or not t_chunk.requires_grad:
                return self._text_suffix_forward(
                    t_chunk, eos_c, kc, vc, prefix_len)

            def _fn(t):
                with self._prompt_autocast(enabled=amp_enabled):
                    return self._text_suffix_forward(
                        t, eos_c, kc, vc, prefix_len)

            return torch.utils.checkpoint.checkpoint(_fn, t_chunk, use_reentrant=False)

        if chunk_size is not None and len(pair_idx) > chunk_size:
            t_c = torch.cat(
                [_run_chunk(s_c[start:start + chunk_size])
                 for start in range(0, len(pair_idx), chunk_size)],
                dim=0,
            )
        else:
            t_c = _run_chunk(s_c)
        return t_a, t_o, t_c

    def construct_soft_prompt(self, t_a, t_o):
        # token_ids indicates the position of [EOS]
        device = self.clip.token_embedding.weight.device
        token_ids = self.tokenizer(self.prompt_template, context_length=8).to(device)

        if self.text_finetune_method == "prompt":
            if self.prompt_tuner is None:
                self.prompt_tuner = PromptTuner(self.clip, self.tokenizer, self.dtype)
            soft_a_o, a_ctx, o_ctx, c_ctx = self.prompt_tuner(t_a, t_o)
            return token_ids, soft_a_o, a_ctx, o_ctx, c_ctx

        tokenized = torch.cat([
                self.tokenizer(tok, context_length=8)
                for tok in t_a + t_o
        ]).to(device)
        orig_token_embedding = self.clip.token_embedding(tokenized)
        soft_a_o = torch.zeros(
            (len(t_a) + len(t_o), orig_token_embedding.size(-1)),
            device=device,
            dtype=orig_token_embedding.dtype,
        )
        for idx, rep in enumerate(orig_token_embedding):
            eos_idx = tokenized[idx].argmax()
            soft_a_o[idx, :] = torch.mean(rep[1:eos_idx, :], axis=0)

        ctx_init = ["a photo of ", "a photo of ", "a photo of "]
        n_ctx = [len(ctx.split()) for ctx in ctx_init]
        prompt = self.tokenizer(ctx_init, context_length=8).to(device)
        with torch.no_grad():
            embedding = self.clip.token_embedding(prompt)

        c_ctx = embedding[0, 1 : 1 + n_ctx[0], :].to(self.dtype)
        a_ctx = embedding[1, 1 : 1 + n_ctx[1], :].to(self.dtype)
        o_ctx = embedding[2, 1 : 1 + n_ctx[2], :].to(self.dtype)
        
        return token_ids, soft_a_o, a_ctx, o_ctx, c_ctx

    def construct_token_tensors(
        self, 
        pair_idx, 
        token_ids,
        soft_a_o,
        a_ctx, o_ctx, c_ctx,
        t_o,
        offset,
        dtype=None,
    ):
        dtype = self.dtype if dtype is None else dtype
        pair_idx = pair_idx.to(soft_a_o.device)
        attr_idx, obj_idx = pair_idx[:, 0], pair_idx[:, 1]
        token_tensor, num_elements = list(), [len(pair_idx), offset, len(t_o)]
        for i_element in range(token_ids.shape[0]):
            class_token_ids = token_ids[i_element].repeat(num_elements[i_element], 1)
            token_tensor.append(self.clip.token_embedding(
                class_token_ids.to(soft_a_o.device)
            ).type(dtype))

        eos_idx = [int(token_ids[i_element].argmax()) for i_element in range(token_ids.shape[0])]
        # soft_att_obj = self.soft_att_obj
        # comp
        token_tensor[0][:, eos_idx[0] - 2, :] = soft_a_o[
            attr_idx
        ].type(dtype)
        token_tensor[0][:, eos_idx[0] - 1, :] = soft_a_o[
            obj_idx + offset
        ].type(dtype)
        token_tensor[0][
            :, 1 : len(c_ctx) + 1, :
        ] = c_ctx.type(dtype)
        # attr
        token_tensor[1][:, eos_idx[1] - 1, :] = soft_a_o[
            :offset
        ].type(dtype)
        token_tensor[1][
            :, 1 : len(a_ctx) + 1, :
        ] = a_ctx.type(dtype)
        # obj
        token_tensor[2][:, eos_idx[2] - 1, :] = soft_a_o[
            offset:
        ].type(dtype)
        token_tensor[2][
            :, 1 : len(o_ctx) + 1, :
        ] = o_ctx.type(dtype)
        return token_tensor

    def set_text_vocab(self, vocab):
        """存储文本词表（id2str 与 pair 索引），供 text_finetune_method='prompt' 时重编码。"""
        self._text_vocab = {
            "t_a": vocab["attr"]["id2str"],
            "t_o": vocab["obj"]["id2str"],
            "all_id_pair": vocab["all_id_pair"],
            # 训练期 t_c 只编码训练集组合，与 pair_label 的 train_pair 索引对齐；
            # 个别词表没有 train_id_pair 时回退到 all_id_pair，保持旧行为。
            "train_id_pair": vocab.get("train_id_pair", vocab["all_id_pair"]),
            "offset": len(vocab["attr"]["id2str"]),
        }
        if self.text_finetune_method == "prompt":
            # 必须在 FSDP 包装前于所有 rank 上初始化 PromptTuner，
            # 否则只有执行静态编码的 rank 0 会创建该子模块，导致各 rank 模块结构不一致。
            self.construct_soft_prompt(vocab["attr"]["id2str"], vocab["obj"]["id2str"])

    def encode_vocab_text_features(self, pair_idx, use_amp=None):
        """用当前 prompt 参数（可训练）编码给定组合集合的文本特征，返回 (t_a, t_o, t_c)。

        Args:
            pair_idx: [K_p, 2] 的 (attr_idx, obj_idx) 张量，t_c 的行序与其保持一致。
            use_amp: 覆盖 self.use_prompt_amp（None 表示沿用配置；初始静态 buffer
                构建时传 False，保持 fp32 与旧行为一致）。

        t_c 的每一行是组合 prompt P^c = [p_1..p_l, w^a, w^o] 过 text encoder 后
        的 EOS token（即论文中的 f_c^t = ψ(P^c)），其中 p 是共享的可学习 prompt、
        w^a/w^o 是属性/物体的可学习词嵌入；组合较多时按 vocab_text_chunk_size
        分块前向，控制峰值显存。
        """
        if self._text_vocab is None:
            raise RuntimeError(
                "set_text_vocab() must be called before encode_vocab_text_features()"
            )
        vocab = self._text_vocab
        amp_enabled = self.use_prompt_amp if use_amp is None else use_amp
        show_progress = self._prompt_progress_enabled()
        show_summary = self._should_log_prompt_summary()
        mode = "train" if self.training else "eval/init"
        if show_summary:
            tqdm.write(
                f"[prompt] start | mode={mode} pairs={len(pair_idx)} "
                f"amp={amp_enabled} dtype={self.prompt_amp_dtype if amp_enabled else torch.float32}"
            )
            start_time = time.perf_counter()
        with self._prompt_autocast(enabled=amp_enabled):
            prompt_dtype = self.prompt_amp_dtype if amp_enabled else None
            token_ids, soft_a_o, a_ctx, o_ctx, c_ctx = self.construct_soft_prompt(
                vocab["t_a"], vocab["t_o"]
            )
            # attr_dropout: regularise learnable word embeddings (CIA-CZSL/Troika: 0.3)
            if self.attr_dropout_rate > 0:
                soft_a_o = F.dropout(
                    soft_a_o, p=self.attr_dropout_rate, training=self.training
                )

            # 训练期文本词表编码的梯度 checkpointing：逐分块前向，只保留分块输入，
            # 反向时逐块重算激活。否则全部 5592 个组合的文本塔激活会同时驻留，
            # 在 ViT-L/14 上瞬间撑爆显存。
            use_ckpt = (
                self.text_encoder_checkpoint and self.training
                and torch.is_grad_enabled()
            )
            chunk_size = self.vocab_text_chunk_size
            if use_ckpt and (chunk_size is None or chunk_size >= 1024):
                chunk_size = 512
            if use_ckpt and not getattr(self, "_ckpt_logged", False):
                self._ckpt_logged = True
                if self._prompt_progress_enabled():
                    print(
                        f"[text_encoder_checkpoint] ACTIVE | pairs={len(pair_idx)} "
                        f"chunk={chunk_size} training={self.training}",
                        flush=True,
                    )
            if show_summary and chunk_size is not None and len(pair_idx) > chunk_size:
                tqdm.write(
                    f"[prompt] chunks={(len(pair_idx) + chunk_size - 1) // chunk_size} "
                    f"chunk_size={chunk_size} ckpt={use_ckpt}"
                )

            # 前缀共享 + EOS 截断（见 _encode_vocab_text_shared）：
            # 3 个模板的前缀各只前向一次，后缀（x / x x / eot）批量前向并复用
            # 前缀 KV 缓存；只计算到 EOS 为止（等价于原全序列因果前向）。
            t_a, t_o, t_c = self._encode_vocab_text_shared(
                pair_idx, token_ids, soft_a_o, a_ctx, o_ctx, c_ctx,
                vocab["offset"], prompt_dtype, amp_enabled, use_ckpt,
                chunk_size,
            )
        if show_summary:
            tqdm.write(f"[prompt] done | {time.perf_counter() - start_time:.3f}s")
        return t_a, t_o, t_c

    def _prompt_progress_enabled(self):
        if not self.prompt_progress:
            return False
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            return torch.distributed.get_rank() == 0
        return True

    def _should_log_prompt_summary(self, interval: float = 2.0) -> bool:
        """汇总行至少间隔 interval 秒，避免每个训练 batch 都刷屏。"""
        if not self._prompt_progress_enabled():
            return False
        now = time.perf_counter()
        if now - self._prompt_last_log_time >= interval:
            self._prompt_last_log_time = now
            return True
        return False

    def _prompt_autocast(self, enabled=None):
        """prompt 词表文本编码专用的 autocast 上下文。

        只降低文本塔前向的峰值显存（fp16/bf16），不会改变视觉 backbone、
        decoder、损失等其余代码路径的 dtype。
        """
        if enabled is None:
            enabled = self.use_prompt_amp
        device_type = "cuda" if torch.cuda.is_available() else "cpu"
        return torch.autocast(
            device_type=device_type,
            dtype=self.prompt_amp_dtype,
            enabled=enabled,
        )
    def get_vocab_text_features(self, epoch_id=None):
        """text_finetune_method='prompt' 时返回与最新 prompt 一致的词表文本特征。

        训练模式（self.training=True）：每 batch 重算（TOMCAT/WARM-CAT 做法），
        t_c 由共享 prompt + 属性/物体词嵌入合成、编码 train_id_pair，与 batch 的
        pair_label（train_pair 索引）对齐，梯度每步都能回到 prompt 参数。
        评估模式：参数冻结，用 all_id_pair 编码一次并按 epoch 缓存（下个 epoch
        参数更新后自动重算），与 evaluator 的 all_id_pair 索引对齐。
        'none' 时返回 None（调用方回退到 buffer）。
        """
        if self.text_finetune_method != "prompt":
            return None
        if self.training:
            return self.encode_vocab_text_features(self._text_vocab["train_id_pair"])
        if (
            self._eval_vocab_text_cache is not None
            and self._eval_vocab_text_cache_epoch == epoch_id
        ):
            return self._eval_vocab_text_cache
        self._eval_vocab_text_cache = self.encode_vocab_text_features(
            self._text_vocab["all_id_pair"]
        )
        self._eval_vocab_text_cache_epoch = epoch_id
        return self._eval_vocab_text_cache
