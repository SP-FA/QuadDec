import math
import torch
from torch import nn
import torch.nn.functional as F

from utils.misc import clone_layers
from model.FFN import FeedForwardNetwork, AddNorm
from model.attention import (
    MultiHeadAttention,
    MultiHeadSlotAttention,
    gumbel_top_k,
)


class DETRDecoderBlock(nn.Module):
    """
    双稀疏 + Slot Attention 竞争的 decoder block。

    Query 稀疏化：Gumbel-Top-K 从 N_e/N_d 中选 k 个激活的 query
    Patch 稀疏化：bias-guided Gumbel-Top-K 选 patch 子集
    Slot Attention：epsilon/delta 用 query-维度 softmax 竞争，防止趋同
    """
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
        p_block_ao=0.0,
        p_block_eps=0.0,
        # ---- 新增超参数 ----
        k_query=4,
        eps_patch_ratio=0.2,
        delta_patch_ratio=0.4,
        gumbel_tau=1.0,
    ):
        super().__init__()
        self.a_q = a_query
        self.o_q = o_query
        self.e_q = epsilon_query
        self.d_q = delta_query
        self.p_block_ao = p_block_ao
        self.p_block_eps = p_block_eps

        self.k_query = k_query
        self.eps_patch_ratio = eps_patch_ratio
        self.delta_patch_ratio = delta_patch_ratio
        self.gumbel_tau = gumbel_tau

        # a/o 仍用标准 cross-attention（全量）
        self.cross_attn_a = MultiHeadAttention(dim, n_heads, dropout)
        self.cross_attn_o = MultiHeadAttention(dim, n_heads, dropout)

        # epsilon/delta 用 Slot Attention（query 维度竞争）
        self.cross_attn_e = MultiHeadSlotAttention(dim, n_heads, dropout)
        self.cross_attn_d = MultiHeadSlotAttention(dim, n_heads, dropout)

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

        # Query 选择器：img_global + query_embed → 激活 logit
        self.query_selector_e = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.ReLU(),
            nn.Linear(dim, 1),
        )
        self.query_selector_d = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.ReLU(),
            nn.Linear(dim, 1),
        )

    def forward(self, feat, query, mask=None, return_attn=False):
        """
        Args:
            feat: [B, M, C], 特征图
            query: [B, N, C] 可学习查询向量
            return_attn: if True, return (output, attn_dict)
        """
        query = F.normalize(query, dim=-1)
        B, N, C = query.shape
        M = feat.shape[1]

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
                seed = torch.randint(0, 2**31, (1,), device=query.device)
                dist.broadcast(seed, src=0)
                rng_state = torch.get_rng_state()
                torch.manual_seed(seed.item())
                block_ao = torch.rand(1, device=query.device).item() < self.p_block_ao
                block_eps = torch.rand(1, device=query.device).item() < self.p_block_eps
                torch.set_rng_state(rng_state)
            else:
                block_ao = torch.rand(1, device=query.device).item() < self.p_block_ao
                block_eps = torch.rand(1, device=query.device).item() < self.p_block_eps
        else:
            block_ao = False
            block_eps = False

        # ---- 1. self-attention mask ----
        mask_sa = torch.zeros(B, N, N, dtype=torch.bool, device=query.device)
        mask_sa[:, a_start:a_end, a_start:a_end] = True
        mask_sa[:, o_start:o_end, o_start:o_end] = True
        if not block_ao:
            mask_sa[:, a_start:a_end, o_start:o_end] = True
            mask_sa[:, o_start:o_end, a_start:a_end] = True
        mask_sa[:, e_start:e_end, e_start:e_end] = True
        if not block_eps:
            mask_sa[:, e_start:e_end, a_start:a_end] = True
            mask_sa[:, e_start:e_end, o_start:o_end] = True
        mask_sa[:, d_start:, :] = True

        x = self.self_attn(query, query, query, mask_sa, normalized=True)[0]
        query = self.add_norm1(query, x)

        q_a = query[:, a_start:a_end, :]   # [B, a_q, C]
        q_o = query[:, o_start:o_end, :]   # [B, o_q, C]
        q_e = query[:, e_start:e_end, :]   # [B, e_q, C]
        q_d = query[:, d_start:d_end, :]   # [B, d_q, C]

        # ---- 2. cross-attention for a and o（全量，标准 attention） ----
        x_a, attn_a = self.cross_attn_a(q_a, feat, feat)
        x_o, attn_o = self.cross_attn_o(q_o, feat, feat)
        x_ao = torch.cat([x_a, x_o], dim=1)  # [B, a_q+o_q, C]

        # ---- 3. Bias 计算（乘积版：overlap / neither） ----
        a_attn_pool = attn_a.mean(dim=2, keepdim=True)  # [B, h, 1, M]
        o_attn_pool = attn_o.mean(dim=2, keepdim=True)  # [B, h, 1, M]

        overlap = (a_attn_pool * o_attn_pool).mean(dim=1).squeeze(1)  # [B, M]
        neither = ((1 - a_attn_pool) * (1 - o_attn_pool)).mean(dim=1).squeeze(1)  # [B, M]

        bias_e = overlap / (overlap.sum(dim=-1, keepdim=True) + 1e-8)  # [B, M]
        bias_d = neither / (neither.sum(dim=-1, keepdim=True) + 1e-8)  # [B, M]

        # ---- 3b. Patch 稀疏化：Gumbel-Top-K ----
        M_e = max(int(M * self.eps_patch_ratio), self.e_q)  # 至少 >= query 数
        M_d = max(int(M * self.delta_patch_ratio), self.d_q)
        M_e = min(M_e, M)
        M_d = min(M_d, M)

        patch_mask_e = gumbel_top_k(bias_e, k=M_e, tau=self.gumbel_tau, hard=True)  # [B, M]
        patch_mask_d = gumbel_top_k(bias_d, k=M_d, tau=self.gumbel_tau, hard=True)  # [B, M]

        # ---- 4a. Query 稀疏化：Gumbel-Top-K 选 k 个 query ----
        # Step 0: 全局图像表示
        img_global = feat.mean(dim=1)  # [B, C]

        # 对每个 query 独立计算激活分数 = selector(img_global + query_embed)
        q_e_embed = query[:, e_start:e_end, :]  # [B, e_q, C]
        q_d_embed = query[:, d_start:d_end, :]  # [B, d_q, C]

        logits_e = self.query_selector_e(
            img_global.unsqueeze(1) + q_e_embed
        ).squeeze(-1)  # [B, e_q]
        logits_d = self.query_selector_d(
            img_global.unsqueeze(1) + q_d_embed
        ).squeeze(-1)  # [B, d_q]

        k_q = min(self.k_query, self.e_q, self.d_q)
        query_mask_e = gumbel_top_k(logits_e, k=k_q, tau=self.gumbel_tau, hard=True)  # [B, e_q]
        query_mask_d = gumbel_top_k(logits_d, k=k_q, tau=self.gumbel_tau, hard=True)  # [B, d_q]

        # 计算并存储负载均衡损失
        self._lb_loss = self.get_load_balance_loss(logits_e, logits_d)

        # 未选中的 query 的 cross-attention 输出直接置零
        q_e_active = q_e * query_mask_e.unsqueeze(-1)  # [B, e_q, C]
        q_d_active = q_d * query_mask_d.unsqueeze(-1)  # [B, d_q, C]

        # ---- 4b. Epsilon Slot Attention（仅对选中 patch 做） ----
        # 构造 patch mask: [B, e_q, M] for cross-attention
        patch_mask_e_exp = patch_mask_e.unsqueeze(1).expand(-1, self.e_q, -1).bool()  # [B, e_q, M]
        x_e, attn_e = self.cross_attn_e(
            q_e_active, feat, feat,
            mask=patch_mask_e_exp,
        )
        # 未选中的 query 输出置零
        x_e = x_e * query_mask_e.unsqueeze(-1)

        # ---- 4c. Delta Slot Attention ----
        patch_mask_d_exp = patch_mask_d.unsqueeze(1).expand(-1, self.d_q, -1).bool()
        x_d, attn_d = self.cross_attn_d(
            q_d_active, feat, feat,
            mask=patch_mask_d_exp,
        )
        x_d = x_d * query_mask_d.unsqueeze(-1)

        # ---- 5. δ 残差减法 ----
        delta_influence = x_d.mean(dim=1)
        delta_influence = self.delta_project(delta_influence)

        x_ao = x_ao - delta_influence.unsqueeze(1)
        x_e = x_e - delta_influence.unsqueeze(1)

        # ---- 6. 合并输出 ----
        x_cross = torch.cat([x_ao, x_e, x_d], dim=1)
        query = self.add_norm2(query, x_cross)
        query = self.ffn(query)

        if return_attn:
            return query, dict(
                attn_a=attn_a, attn_o=attn_o,
                attn_e=attn_e, attn_d=attn_d,
                bias_e=bias_e, bias_d=bias_d,
                patch_mask_e=patch_mask_e, patch_mask_d=patch_mask_d,
                query_mask_e=query_mask_e, query_mask_d=query_mask_d,
                logits_e=logits_e, logits_d=logits_d,
            )
        return query

    def get_load_balance_loss(self, logits_e, logits_d):
        """
        计算负载均衡损失（负 entropy），权重很小，仅供所有 query 都不被遗忘。

        Args:
            logits_e: [B, e_q]
            logits_d: [B, d_q]
        Returns:
            scalar loss
        """
        usage_e = logits_e.softmax(dim=-1).mean(dim=0)  # [e_q]
        usage_d = logits_d.softmax(dim=-1).mean(dim=0)  # [d_q]
        # negative entropy → 鼓励使用分布均匀
        loss_e = (usage_e * usage_e.log()).sum()
        loss_d = (usage_d * usage_d.log()).sum()
        return loss_e + loss_d


class DETRDecoder(nn.Module):
    def __init__(
        self, 
        dim=512,
        dim_ffn=1024,
        dropout=0.1,
        activation="relu",
        n_heads=8, 
        num_layers=6,
        a_query=10,
        o_query=10,
        epsilon_query=10,
        delta_query=10,
        p_block_ao=0.0,
        p_block_eps=0.0,
        # ---- 新增超参数 ----
        k_query=4,
        eps_patch_ratio=0.2,
        delta_patch_ratio=0.4,
        gumbel_tau=1.0,
    ):
        super().__init__()
        num_query = a_query + o_query + epsilon_query + delta_query
        self.query = nn.Embedding(num_query, dim)

        decoder_layer = DETRDecoderBlock(
            dim,
            dim_ffn,
            dropout,
            activation,
            n_heads,
            a_query,
            o_query,
            epsilon_query,
            delta_query,
            p_block_ao,
            p_block_eps,
            k_query=k_query,
            eps_patch_ratio=eps_patch_ratio,
            delta_patch_ratio=delta_patch_ratio,
            gumbel_tau=gumbel_tau,
        )
        self.layers = clone_layers(decoder_layer, num_layers)

        self.num_layers = num_layers
        dim = decoder_layer.cross_attn_a.dim
        self.norm = nn.LayerNorm(dim)
    
    def forward(self, feat, return_attention=False):
        feat = feat.detach()
        B = feat.shape[0]
        x = self.query.weight
        x = x.unsqueeze(0).expand(B, -1, -1)

        intermediate = []
        attn_list = []
        for layer in self.layers:
            if return_attention:
                x, attn_dict = layer(feat, x, return_attn=True)
                attn_list.append(attn_dict)
            else:
                x = layer(feat, x)
            intermediate.append(self.norm(x))
        intermediate = torch.stack(intermediate)
        if return_attention:
            return intermediate, attn_list
        return intermediate

    def get_load_balance_loss(self, attn_list):
        """
        从所有层的 attn_dict 中提取 logits 并计算负载均衡损失。
        """
        total_loss = 0.0
        for attn_dict in attn_list:
            if 'logits_e' in attn_dict and 'logits_d' in attn_dict:
                total_loss = total_loss + self.layers[0].get_load_balance_loss(
                    attn_dict['logits_e'], attn_dict['logits_d']
                )
        return total_loss / len(attn_list) if attn_list else 0.0


class DETRDecoderBlock_PostSoftmax(nn.Module):
    def __init__(
        self,
        dim=512,
        dim_ffn=1024,
        dropout=0.1,
        activation="relu",
        n_heads=8,
        a_query=10,
        o_query=10,
        epsilon_query=10,
        delta_query=10,
    ):
        super().__init__()
        self.a_q = a_query
        self.o_q = o_query
        self.e_q = epsilon_query
        self.d_q = delta_query

        self.cross_attn_a = MultiHeadAttention(dim, n_heads, dropout)
        self.cross_attn_o = MultiHeadAttention(dim, n_heads, dropout)
        self.cross_attn_e = MultiHeadAttention(dim, n_heads, dropout)
        self.cross_attn_d = MultiHeadAttention(dim, n_heads, dropout)
        self.add_norm1 = AddNorm(dim, dropout)

        self.self_attn = MultiHeadAttention(dim, n_heads, dropout)
        self.add_norm2 = AddNorm(dim, dropout)

        self.ffn = FeedForwardNetwork(dim, dim_ffn, dropout, activation)

    def forward(self, feat, query, mask=None):
        """
        Args:
            feat: [B, M, C], 特征图
            query: [B, N, C] 可学习查询向量
        """
        query = F.normalize(query, dim=-1)
        B, N, C = query.shape

        a_start = 0
        a_end = self.a_q
        o_start = a_end
        o_end = o_start + self.o_q
        e_start = o_end
        e_end = e_start + self.e_q
        d_start = e_end
        d_end = d_start + self.d_q

        mask = torch.zeros(B, N, N, dtype=torch.bool, device=query.device)

        # a 组：可以看所有 a 和所有 o
        mask[:, a_start:a_end, a_start:a_end] = True
        mask[:, a_start:a_end, o_start:o_end] = True

        # o 组：可以看所有 a 和所有 o
        mask[:, o_start:o_end, a_start:a_end] = True
        mask[:, o_start:o_end, o_start:o_end] = True

        # epsilon 组：可以看所有 a、所有 o 以及所有 epsilon
        mask[:, e_start:e_end, a_start:a_end] = True
        mask[:, e_start:e_end, o_start:o_end] = True
        mask[:, e_start:e_end, e_start:e_end] = True

        # delta 组：可以看所有 token
        mask[:, d_start:, :] = True

        x = self.self_attn(query, query, query, mask, normalized=True)[0]
        query = self.add_norm1(query, x)

        # 分离 query
        q_a = query[:, a_start:a_end, :]   # [B, a_q, C]
        q_o = query[:, o_start:o_end, :]   # [B, o_q, C]
        q_e = query[:, e_start:e_end, :]   # [B, e_q, C]
        q_d = query[:, d_start:d_end, :]   # [B, d_q, C]

        # o 和 a 各自使用独立的 cross-attention 权重，同时获取注意力图
        x_a, attn_a = self.cross_attn_a(q_a, feat, feat)
        x_o, attn_o = self.cross_attn_o(q_o, feat, feat)
        x_ao = torch.cat([x_a, x_o], dim=1)

        a_attn_pool = attn_a.mean(dim=2, keepdim=True)
        o_attn_pool = attn_o.mean(dim=2, keepdim=True)

        overlap = a_attn_pool * o_attn_pool  # 逐元素乘
        bias_e = F.softmax(overlap, dim=-1)  # 重新归一化为概率分布
        
        bias_d = 1.0 - bias_e

        bias_e_full = bias_e.expand(-1, -1, self.e_q, -1)   # [B, h, e_q, M]
        bias_d_full = bias_d.expand(-1, -1, self.d_q, -1)   # [B, h, d_q, M]

        # epsilon 和 delta 各自使用独立的 cross-attention 权重
        x_e = self.cross_attn_e(q_e, feat, feat, bias=bias_e_full)[0]
        x_d = self.cross_attn_d(q_d, feat, feat, bias=bias_d_full)[0]

        x_cross = torch.cat([x_ao, x_e, x_d], dim=1)
        query = self.add_norm2(query, x_cross)
        query = self.ffn(query)
        return query


class DETRDecoderBlock_PreSoftmax(nn.Module):
    def __init__(
        self,
        dim=512,
        dim_ffn=1024,
        dropout=0.1,
        activation="relu",
        n_heads=8,
        a_query=10,
        o_query=10,
        epsilon_query=10,
        delta_query=10,
    ):
        super().__init__()
        self.a_q = a_query
        self.o_q = o_query
        self.e_q = epsilon_query
        self.d_q = delta_query

        self.cross_attn_a = MultiHeadAttention(dim, n_heads, dropout)
        self.cross_attn_o = MultiHeadAttention(dim, n_heads, dropout)
        self.cross_attn_e = MultiHeadAttention(dim, n_heads, dropout)
        self.cross_attn_d = MultiHeadAttention(dim, n_heads, dropout)
        self.add_norm1 = AddNorm(dim, dropout)

        self.self_attn = MultiHeadAttention(dim, n_heads, dropout)
        self.add_norm2 = AddNorm(dim, dropout)

        self.ffn = FeedForwardNetwork(dim, dim_ffn, dropout, activation)

    def forward(self, feat, query, mask=None):
        """
        Args:
            feat: [B, M, C], 特征图
            query: [B, N, C] 可学习查询向量
        """
        query = F.normalize(query, dim=-1)
        B, N, C = query.shape

        a_start = 0
        a_end = self.a_q
        o_start = a_end
        o_end = o_start + self.o_q
        e_start = o_end
        e_end = e_start + self.e_q
        d_start = e_end
        d_end = d_start + self.d_q

        mask = torch.zeros(B, N, N, dtype=torch.bool, device=query.device)

        # a
        mask[:, a_start:a_end, a_start:a_end] = True
        mask[:, a_start:a_end, o_start:o_end] = True
        # o
        mask[:, o_start:o_end, a_start:a_end] = True
        mask[:, o_start:o_end, o_start:o_end] = True
        # epsilon
        mask[:, e_start:e_end, a_start:a_end] = True
        mask[:, e_start:e_end, o_start:o_end] = True
        mask[:, e_start:e_end, e_start:e_end] = True
        # delta
        mask[:, d_start:, :] = True

        x = self.self_attn(query, query, query, mask, normalized=True)[0]
        query = self.add_norm1(query, x)

        # 分离 query
        q_a = query[:, a_start:a_end, :]
        q_o = query[:, o_start:o_end, :]
        q_e = query[:, e_start:e_end, :]
        q_d = query[:, d_start:d_end, :]

        # o 和 a 各自使用独立的 cross-attention 权重，同时获取注意力图
        x_a, attn_a = self.cross_attn_a(q_a, feat, feat)
        x_o, attn_o = self.cross_attn_o(q_o, feat, feat)
        x_ao = torch.cat([x_a, x_o], dim=1)

        a_attn_pool = attn_a.mean(dim=2, keepdim=True)
        o_attn_pool = attn_o.mean(dim=2, keepdim=True)

        overlap = a_attn_pool * o_attn_pool  # 逐元素乘
        bias_e = F.softmax(overlap, dim=-1)  # 重新归一化为概率分布
        
        bias_d = 1.0 - bias_e

        bias_e_full = bias_e.expand(-1, -1, self.e_q, -1)
        bias_d_full = bias_d.expand(-1, -1, self.d_q, -1)

        # epsilon 和 delta 各自使用独立的 cross-attention 权重
        x_e = self.cross_attn_e(q_e, feat, feat, bias=bias_e_full)[0]
        x_d = self.cross_attn_d(q_d, feat, feat, bias=bias_d_full)[0]

        x_cross = torch.cat([x_ao, x_e, x_d], dim=1)
        query = self.add_norm2(query, x_cross)
        query = self.ffn(query)
        return query


def topk_mask_from_weight(weight, k):
    """
    weight: [B, h, Nq, M]  (未归一化的权重或概率)
    返回: mask [B, Nq, M]  (已处理 head 维度，取 mean 或 max 后选 topk)
    """
    # 将多头权重取平均，得到 [B, Nq, M]
    # avg_weight = weight.mean(dim=1)   # [B, Nq, M]
    # 获取 topk 索引
    _, topk_idx = torch.topk(weight, k, dim=-1)   # [B, Nq, K]
    mask = torch.zeros_like(weight)               # [B, Nq, M]
    mask.scatter_(-1, topk_idx, 1.0)
    return mask


class DETRDecoderBlock_TopkSparse(nn.Module):
    def __init__(
        self,
        dim=512,
        dim_ffn=1024,
        dropout=0.1,
        activation="relu",
        n_heads=8,
        a_query=10,
        o_query=10,
        epsilon_query=10,
        delta_query=10,
    ):
        super().__init__()
        self.a_q = a_query
        self.o_q = o_query
        self.e_q = epsilon_query
        self.d_q = delta_query

        self.cross_attn_a = MultiHeadAttention(dim, n_heads, dropout)
        self.cross_attn_o = MultiHeadAttention(dim, n_heads, dropout)
        self.cross_attn_e = MultiHeadAttention(dim, n_heads, dropout)
        self.cross_attn_d = MultiHeadAttention(dim, n_heads, dropout)
        self.add_norm1 = AddNorm(dim, dropout)

        self.self_attn = MultiHeadAttention(dim, n_heads, dropout)
        self.add_norm2 = AddNorm(dim, dropout)

        self.ffn = FeedForwardNetwork(dim, dim_ffn, dropout, activation)

    def forward(self, feat, query, mask=None):
        """
        Args:
            feat: [B, M, C], 特征图
            query: [B, N, C] 可学习查询向量
        """
        query = F.normalize(query, dim=-1)
        B, N, C = query.shape

        a_start = 0
        a_end = self.a_q
        o_start = a_end
        o_end = o_start + self.o_q
        e_start = o_end
        e_end = e_start + self.e_q
        d_start = e_end
        d_end = d_start + self.d_q

        mask = torch.zeros(B, N, N, dtype=torch.bool, device=query.device)

        # a 组：可以看所有 a 和所有 o
        mask[:, a_start:a_end, a_start:a_end] = True
        mask[:, a_start:a_end, o_start:o_end] = True

        # o 组：可以看所有 a 和所有 o
        mask[:, o_start:o_end, a_start:a_end] = True
        mask[:, o_start:o_end, o_start:o_end] = True

        # epsilon 组：可以看所有 a、所有 o 以及所有 epsilon
        mask[:, e_start:e_end, a_start:a_end] = True
        mask[:, e_start:e_end, o_start:o_end] = True
        mask[:, e_start:e_end, e_start:e_end] = True

        # delta 组：可以看所有 token
        mask[:, d_start:, :] = True

        x = self.self_attn(query, query, query, mask, normalized=True)[0]
        query = self.add_norm1(query, x)

        # 分离 query
        q_a = query[:, a_start:a_end, :]   # [B, a_q, C]
        q_o = query[:, o_start:o_end, :]   # [B, o_q, C]
        q_e = query[:, e_start:e_end, :]   # [B, e_q, C]
        q_d = query[:, d_start:d_end, :]   # [B, d_q, C]

        # o 和 a 各自使用独立的 cross-attention 权重，同时获取注意力图
        x_a, attn_a = self.cross_attn_a(q_a, feat, feat)
        x_o, attn_o = self.cross_attn_o(q_o, feat, feat)
        x_ao = torch.cat([x_a, x_o], dim=1)

        a_attn_pool = attn_a.mean(dim=2, keepdim=True)
        o_attn_pool = attn_o.mean(dim=2, keepdim=True)

        overlap = a_attn_pool * o_attn_pool
        interest_weight = F.softmax(overlap, dim=-1)   # [B, h, 1, M]
        # 对 head 维度平均，用于选 TopK
        avg_interest = interest_weight.mean(dim=1)     # [B, 1, M]

        # 取 TopK，得到 mask_e [B, 1, M]，其中 1 表示允许注意的 token
        K = 16  # 超参数，按需调整
        K = min(K, feat.shape[1])
        mask_e = topk_mask_from_weight(avg_interest, k=K)   # [B, 1, M]
        mask_e = mask_e.repeat(1, q_e.shape[1], 1)  # [B, N_e, M]

        # 互补：直接用 1 - interest_weight 再平均
        comp_weight = 1.0 - interest_weight
        avg_comp = comp_weight.mean(dim=1)

        mask_d = topk_mask_from_weight(avg_comp, k=K)  # [B, 1, M]
        mask_d = mask_d.repeat(1, q_d.shape[1], 1)  # [B, N_e, M]

        # epsilon 和 delta 各自使用独立的 cross-attention 权重
        x_e = self.cross_attn_e(q_e, feat, feat, mask=mask_e)[0]
        x_d = self.cross_attn_d(q_d, feat, feat, mask=mask_d)[0]
        
        x_cross = torch.cat([x_ao, x_e, x_d], dim=1)
        query = self.add_norm2(query, x_cross)
        query = self.ffn(query)
        return query
