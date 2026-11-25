import torch
from torch import nn
import torch.nn.functional as F

from utils.misc import clone_layers
from model.FFN import FeedForwardNetwork, AddNorm
from model.attention import MultiHeadAttention


class QuadDec_DETRDecoderBlock(nn.Module):
    def __init__(
        self,
        dim=512,
        dim_ffn=1024,
        dropout=0.1,
        activation="relu",
        n_heads=8,
        a_query=50,
        o_query=50,
        epsilon_query=50,
        delta_query=50,
        k_query=4,
        p_block_ao=0.0,
        p_block_eps=0.0,
        # patch ratio
        eps_patch_ratio=0.2,
        delta_patch_ratio=0.4,
    ):
        super().__init__()
        self.a_q = a_query
        self.o_q = o_query
        self.e_q = epsilon_query
        self.d_q = delta_query
        self.k = k_query
        self.eps_patch_ratio = eps_patch_ratio
        self.delta_patch_ratio = delta_patch_ratio

        # a/o 标准 cross-attention（全量 patch）
        self.cross_attn_a = MultiHeadAttention(dim, n_heads, dropout)
        self.cross_attn_o = MultiHeadAttention(dim, n_heads, dropout)

        self.cross_attn_e = MultiHeadAttention(dim, n_heads, dropout)
        self.cross_attn_d = MultiHeadAttention(dim, n_heads, dropout)

        self.add_norm1 = AddNorm(dim, dropout)
        self.self_attn = MultiHeadAttention(dim, n_heads, dropout)
        self.add_norm2 = AddNorm(dim, dropout)
        self.ffn = FeedForwardNetwork(dim, dim_ffn, dropout, activation)

        # δ 影响投影
        self.delta_project = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.ReLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, feat, query, mask_sa=None):
        """
        Args:
            feat:   [B, M, C]  特征图
            query:  [B, 4*k, C]  四组已选好的 query（a, o, e, d 各 k 个）
        """
        B = feat.shape[0]
        M = feat.shape[1]

        a_start = 0
        a_end = self.a_q
        o_start = a_end
        o_end = o_start + self.o_q
        e_start = o_end
        e_end = e_start + self.e_q
        d_start = e_end
        d_end = d_start + self.d_q

        x = self.self_attn(query, query, query, mask_sa)[0]  # , normalized=True
        query = self.add_norm1(query, x)

        q_a = query[:, a_start:a_end, :]
        q_o = query[:, o_start:o_end, :]
        q_e = query[:, e_start:e_end, :]
        q_d = query[:, d_start:d_end, :]

        # ---- 2. cross-attention for a and o（全量 patch，标准 attention） ----
        x_a, attn_a = self.cross_attn_a(q_a, feat, feat)
        x_o, attn_o = self.cross_attn_o(q_o, feat, feat)
        x_ao = torch.cat([x_a, x_o], dim=1)  # [B, 2k, C]

        # ---- 3. Hard Mask 计算（top-k ratio：限制 epsilon/delta 的关注范围） ----
        a_attn_pool = attn_a.mean(dim=1).mean(dim=1)  # [B, M]
        o_attn_pool = attn_o.mean(dim=1).mean(dim=1)  # [B, M]

        overlap = (     a_attn_pool  *      o_attn_pool )  # [B, M]
        neither = ((1 - a_attn_pool) * (1 - o_attn_pool))  # [B, M]

        k_e = int(M * self.eps_patch_ratio)
        k_d = int(M * self.delta_patch_ratio)

        _, idx_e = torch.topk(overlap, k_e, dim=-1)    # [B, k_e]
        _, idx_d = torch.topk(neither, k_d, dim=-1)    # [B, k_d]

        # ---- 构建硬 mask（0/1 float），用于 cross-attn 和可视化 ----
        mask_e_hard = torch.zeros(B, M, device=feat.device)  # [B, M]
        mask_d_hard = torch.zeros(B, M, device=feat.device)  # [B, M]
        mask_e_hard.scatter_(1, idx_e, 1.0)
        mask_d_hard.scatter_(1, idx_d, 1.0)

        # 扩展为 cross-attn 需要的 bool mask: [B, k, M]
        mask_e_bool = mask_e_hard.unsqueeze(1).expand(-1, self.k, -1).bool()
        mask_d_bool = mask_d_hard.unsqueeze(1).expand(-1, self.k, -1).bool()

        # ---- Epsilon / Delta cross-attention（区域被 mask 强制限制） ----
        x_e, attn_e = self.cross_attn_e(q_e, feat, feat, mask=mask_e_bool)
        x_d, attn_d = self.cross_attn_d(q_d, feat, feat, mask=mask_d_bool)

        # ---- 5. δ 残差减法 ----
        delta_influence = x_d.mean(dim=1)
        delta_influence = self.delta_project(delta_influence)

        x_ao = x_ao - delta_influence.unsqueeze(1)
        x_e  = x_e  - delta_influence.unsqueeze(1)

        x_cross = torch.cat([x_ao, x_e, x_d], dim=1)
        query = self.add_norm2(query, x_cross)
        query = self.ffn(query)

        return query


class QuadDec_DETRDecoder(nn.Module):
    def __init__(
        self,
        dim=512,
        dim_ffn=1024,
        dropout=0.1,
        activation="relu",
        n_heads=8,
        num_layers=6,
        a_query=50,
        o_query=50,
        epsilon_query=50,
        delta_query=50,
        p_block_ao=0.0,
        p_block_eps=0.0,
        k_query=4,
        eps_patch_ratio=0.2,
        delta_patch_ratio=0.4,
    ):
        super().__init__()
        self.a_q = a_query
        self.o_q = o_query
        self.e_q = epsilon_query
        self.d_q = delta_query

        self.p_block_ao = p_block_ao
        self.p_block_eps = p_block_eps

        self.k = k_query

        num_query = a_query + o_query + epsilon_query + delta_query
        self.query = nn.Embedding(num_query, dim)

        decoder_layer = QuadDec_DETRDecoderBlock(
            dim=dim,
            dim_ffn=dim_ffn,
            dropout=dropout,
            activation=activation,
            n_heads=n_heads,
            a_query=a_query,
            o_query=o_query,
            epsilon_query=epsilon_query,
            delta_query=delta_query,
            k_query=k_query,
            p_block_ao=p_block_ao,
            p_block_eps=p_block_eps,
            eps_patch_ratio=eps_patch_ratio,
            delta_patch_ratio=delta_patch_ratio,
        )
        self.layers = clone_layers(decoder_layer, num_layers)
        self.num_layers = num_layers
        self.norm = nn.LayerNorm(dim)

    def forward(self, feat, img_global=None):
        # feat = feat.detach()
        B = feat.shape[0]

        # full query embeddings
        Q_full = self.query.weight.unsqueeze(0).expand(B, -1, -1)  # [B, N_total, C]
        a_start = 0
        a_end = self.a_q
        o_start = a_end
        o_end = o_start + self.o_q
        e_start = o_end
        e_end = e_start + self.e_q
        d_start = e_end
        d_end = d_start + self.d_q
        
        # ---- BMP-Net inspired probabilistic blocking ----
        if self.training:
            import torch.distributed as dist
            if dist.is_initialized():
                seed = torch.randint(0, 2**31, (1,), device=Q_full.device)
                dist.broadcast(seed, src=0)
                rng_state = torch.get_rng_state()
                torch.manual_seed(seed.item())
                block_ao = torch.rand(1, device=Q_full.device).item() < self.p_block_ao
                block_eps = torch.rand(1, device=Q_full.device).item() < self.p_block_eps
                torch.set_rng_state(rng_state)
            else:
                block_ao = torch.rand(1, device=Q_full.device).item() < self.p_block_ao
                block_eps = torch.rand(1, device=Q_full.device).item() < self.p_block_eps
        else:
            block_ao = False
            block_eps = False

        # ---- self-attention mask ----
        B, N, C = Q_full.shape
        mask_sa = torch.zeros(B, N, N, dtype=torch.bool, device=Q_full.device)
        mask_sa[:, a_start:a_end, a_start:a_end] = True
        mask_sa[:, o_start:o_end, o_start:o_end] = True
        mask_sa[:, e_start:e_end, e_start:e_end] = True
        mask_sa[:, d_start:d_end,        :     ] = True
        if not block_ao:
            mask_sa[:, a_start:a_end, o_start:o_end] = True
            mask_sa[:, o_start:o_end, a_start:a_end] = True
        if not block_eps:
            mask_sa[:, e_start:e_end, a_start:o_end] = True

        # img_global 目前不参与 query 选择（四组 query 全部进入 decoder）
        # ---- 逐层前向：返回最后一层（每个 block 的输出都已 norm 做残差） ----
        x = Q_full
        for layer in self.layers:
            x = layer(feat, x, mask_sa)
        return self.norm(x)
