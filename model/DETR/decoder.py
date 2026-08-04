import math
import torch
from torch import nn
import torch.nn.functional as F

from utils.misc import clone_layers
from model.FFN import FeedForwardNetwork, AddNorm
from model.attention import (
    MultiHeadAttention,
    MultiHeadSlotAttention,
)


# ---------------------------------------------------------------------------
# 工具函数：Gumbel-Top-K（可微的 top-k 硬选择）
# ---------------------------------------------------------------------------
def gumbel_top_k(logits, k, tau=1.0, hard=True):
    """
    从 logits 中用 Gumbel 噪声扰动后选出 top-k 个位置，返回 soft/hard mask。

    Args:
        logits: [..., N]  每个候选项的分数（数值越大被选概率越高）
        k: int            选几个
        tau: float        softmax/sigmoid 温度（越小越接近硬选择）
        hard: bool        是否使用 Straight-Through（前向硬 0/1，反向 soft 梯度）

    Returns:
        mask: [..., N]    hard=True 时恰好 k 个 1 的 0/1 张量（带 soft 梯度）
    """
    # 1. 加 Gumbel 噪声
    g = -torch.log(-torch.log(torch.rand_like(logits) + 1e-8) + 1e-8)
    noisy = logits + g

    # 2. 取第 k 大的值作为阈值
    topk_vals, topk_idx = torch.topk(noisy, k, dim=-1)
    threshold = topk_vals[..., -1:]  # [..., 1]

    # 3. Sigmoid 松弛："大于阈值"
    y_soft = torch.sigmoid((noisy - threshold) / tau)

    if not hard:
        return y_soft

    # 4. Straight-Through: 前向硬 mask, 反向用 soft 梯度
    # y_hard = (noisy >= threshold).float()
    # 保证恰好 k 个（处理阈值处可能的 tie）
    y_hard = torch.zeros_like(noisy)
    # 直接用topk索引赋值，严格恰好k个，彻底避免tie
    y_hard.scatter_(-1, topk_idx, 1.0)
    # 由于 Gumbel 噪声连续，tie 几乎不可能，但做一次 safecast
    return (y_hard - y_soft).detach() + y_soft


def gumbel_top_k_index(logits, k, tau=1.0):
    mask = gumbel_top_k(logits, k, tau)  # [B, N]
    nonzero = mask.nonzero(as_tuple=False)

    B = mask.shape[0]
    indices = nonzero[:, 1].view(B, k).contiguous()  # [B, k]
    return indices, mask


class QuadDec_DETRDecoderBlock(nn.Module):
    """
    双稀疏 + Slot Attention 竞争的 decoder block。

    输入是已经选好的 k=k_query 个 query（4 组各 k 个，共 4k 个）。
    Patch 稀疏化：bias-guided Gumbel-Top-K 选 patch 子集。
    Slot Attention：epsilon/delta 用 query-维度 softmax 竞争，防止趋同。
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
        k_query=4,
        p_block_ao=0.0,
        p_block_eps=0.0,
        # patch ratio
        eps_patch_ratio=0.2,
        delta_patch_ratio=0.4,
        gumbel_tau=1.0,
    ):
        super().__init__()
        self.a_q = a_query
        self.o_q = o_query
        self.e_q = epsilon_query
        self.d_q = delta_query
        self.k = k_query
        self.eps_patch_ratio = eps_patch_ratio
        self.delta_patch_ratio = delta_patch_ratio
        self.gumbel_tau = gumbel_tau

        # a/o 标准 cross-attention（全量 patch）
        self.cross_attn_a = MultiHeadAttention(dim, n_heads, dropout)
        self.cross_attn_o = MultiHeadAttention(dim, n_heads, dropout)

        # epsilon/delta 用 Slot Attention（query 维度竞争）
        # self.cross_attn_e = MultiHeadSlotAttention(dim, n_heads, dropout)
        # self.cross_attn_d = MultiHeadSlotAttention(dim, n_heads, dropout)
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

    def forward(self, feat, query, mask_sa=None, return_attn=False):
        """
        Args:
            feat:   [B, M, C]  特征图
            query:  [B, 4*k, C]  四组已选好的 query（a, o, e, d 各 k 个）
            return_attn: if True, return (output, attn_dict)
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

        if return_attn:
            # 返回硬 mask（0/1 float），扩展为 [B, k, M] 方便可视化
            return query, dict(
                attn_a=attn_a, attn_o=attn_o,
                attn_e=attn_e, attn_d=attn_d,
                mask_e=overlap.unsqueeze(1).expand(-1, self.k, -1),
                mask_d=neither.unsqueeze(1).expand(-1, self.k, -1),
                overlap=overlap, neither=neither,
            )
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

        self.k = k_query
        self.gumbel_tau = gumbel_tau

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
            gumbel_tau=gumbel_tau,
        )
        self.layers = clone_layers(decoder_layer, num_layers)
        self.num_layers = num_layers
        self.norm = nn.LayerNorm(dim)

        # Query 选择器（四组各一套）—— 放在 Decoder 级别
        self.query_selector_a = self._make_selector(dim)
        self.query_selector_o = self._make_selector(dim)
        self.query_selector_e = self._make_selector(dim)
        self.query_selector_d = self._make_selector(dim)

    @staticmethod
    def _make_selector(dim):
        return nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.ReLU(),
            nn.Linear(dim, 1),
        )

    def _select_group(self, selector, query_embed, img_global):
        """
        对一组 query 用 CLIP [CLS] 计算激活分数并做 Gumbel-Top-K 选择。

        Args:
            selector:      MLP (dim → 1)
            query_embed:   [B, N_q, C]  当前层的 query embedding
            img_global:    [B, C]        CLIP [CLS] token

        Returns:
            indices: [B, k]  选中的 query 索引
            logits:  [B, N_q] 原始 logits（负载均衡损失用）
        """
        k = min(self.k, query_embed.shape[1])
        logits = selector(img_global.unsqueeze(1) + query_embed).squeeze(-1)  # [B, N_q]
        index, mask = gumbel_top_k_index(logits, k, self.gumbel_tau)
        return index, logits
    

    def get_load_balance_loss(self, logits):
        """单组 query 的负载均衡损失（负 entropy）"""
        usage = logits.softmax(dim=-1).mean(dim=0)  # [N_q]
        return (usage * usage.log()).sum()

    def forward(self, feat, return_attention=False, img_global=None):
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
        # mask_sa = torch.zeros(B, self.k * 4, self.k * 4, dtype=torch.bool, device=Q_full.device)
        # mask_sa[:, 0         :self.k    , 0         :self.k    ] = True
        # mask_sa[:, self.k    :self.k * 2, self.k    :self.k * 2] = True
        # mask_sa[:, self.k * 2:self.k * 3, self.k * 2:self.k * 3] = True
        # mask_sa[:, self.k * 3:          ,           :          ] = True
        # if not block_ao:
        #     mask_sa[:, 0         :self.k    , self.k:self.k * 2] = True
        #     mask_sa[:, self.k    :self.k * 2, 0     :self.k    ] = True
        # if not block_eps:
        #     mask_sa[:, self.k * 2:self.k * 3, 0     :self.k * 2] = True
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

        # ---- Query 选择（Decoder 级别，只在进入 block 前做一次） ----
        if img_global is None:
            img_global = feat.mean(dim=1)

        # 第一层 self-attn 前的初始状态下做选择（用原始 query embedding）
        # q_emb_a = Q_full[:, a_start:a_end, :]  # [B, a_q, C]
        # q_emb_o = Q_full[:, o_start:o_end, :]
        # q_emb_e = Q_full[:, e_start:e_end, :]
        # q_emb_d = Q_full[:, d_start:d_end, :]

        # idx_a, logits_a = self._select_group(self.query_selector_a, q_emb_a, img_global)
        # idx_o, logits_o = self._select_group(self.query_selector_o, q_emb_o, img_global)
        # idx_e, logits_e = self._select_group(self.query_selector_e, q_emb_e, img_global)
        # idx_d, logits_d = self._select_group(self.query_selector_d, q_emb_d, img_global)

        # 负载均衡损失
        # self._lb_loss = (
        #     self.get_load_balance_loss(logits_a)
        #     + self.get_load_balance_loss(logits_o)
        #     + self.get_load_balance_loss(logits_e)
        #     + self.get_load_balance_loss(logits_d)
        # )

        k = self.k

        # Gather 选中的 query → [B, 4k, C]
        # q_a_sel = torch.gather(q_emb_a, 1, idx_a.unsqueeze(-1).expand(-1, -1, C))
        # q_o_sel = torch.gather(q_emb_o, 1, idx_o.unsqueeze(-1).expand(-1, -1, C))
        # q_e_sel = torch.gather(q_emb_e, 1, idx_e.unsqueeze(-1).expand(-1, -1, C))
        # q_d_sel = torch.gather(q_emb_d, 1, idx_d.unsqueeze(-1).expand(-1, -1, C))
        # x = torch.cat([q_a_sel, q_o_sel, q_e_sel, q_d_sel], dim=1)  # [B, 4k, C]

        # ---- 逐层前向（只操作选中的 query） ----
        x = Q_full
        intermediate = []
        attn_list = []
        for layer in self.layers:
            if return_attention:
                x, attn_dict = layer(feat, x, mask_sa, return_attn=True)
                attn_list.append(attn_dict)
            else:
                x = layer(feat, x, mask_sa)
            intermediate.append(self.norm(x))

        # ---- Scatter 回全尺寸输出 ----
        # full_intermediate = []
        # for out in intermediate:  # out: [B, 4k, C]
        #     o_a, o_o, o_e, o_d = torch.split(out, k, dim=1)  # each [B, k, C]

        #     full_a = torch.zeros(B, self.a_q, C, dtype=out.dtype, device=out.device)
        #     full_o = torch.zeros(B, self.o_q, C, dtype=out.dtype, device=out.device)
        #     full_e = torch.zeros(B, self.e_q, C, dtype=out.dtype, device=out.device)
        #     full_d = torch.zeros(B, self.d_q, C, dtype=out.dtype, device=out.device)

        #     full_a.scatter_(1, idx_a.unsqueeze(-1).expand(-1, -1, C), o_a)
        #     full_o.scatter_(1, idx_o.unsqueeze(-1).expand(-1, -1, C), o_o)
        #     full_e.scatter_(1, idx_e.unsqueeze(-1).expand(-1, -1, C), o_e)
        #     full_d.scatter_(1, idx_d.unsqueeze(-1).expand(-1, -1, C), o_d)

        #     full_intermediate.append(torch.cat([full_a, full_o, full_e, full_d], dim=1))

        # intermediate = torch.stack(full_intermediate)
        if return_attention:
            return intermediate, attn_list
        return intermediate


# ---------------------------------------------------------------------------
# 以下为原有变体（保留，不做改动）
# ---------------------------------------------------------------------------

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

        mask[:, a_start:a_end, a_start:a_end] = True
        mask[:, a_start:a_end, o_start:o_end] = True
        mask[:, o_start:o_end, a_start:a_end] = True
        mask[:, o_start:o_end, o_start:o_end] = True
        mask[:, e_start:e_end, a_start:a_end] = True
        mask[:, e_start:e_end, o_start:o_end] = True
        mask[:, e_start:e_end, e_start:e_end] = True
        mask[:, d_start:, :] = True

        x = self.self_attn(query, query, query, mask, normalized=True)[0]
        query = self.add_norm1(query, x)

        q_a = query[:, a_start:a_end, :]
        q_o = query[:, o_start:o_end, :]
        q_e = query[:, e_start:e_end, :]
        q_d = query[:, d_start:d_end, :]

        x_a, attn_a = self.cross_attn_a(q_a, feat, feat)
        x_o, attn_o = self.cross_attn_o(q_o, feat, feat)
        x_ao = torch.cat([x_a, x_o], dim=1)

        a_attn_pool = attn_a.mean(dim=2, keepdim=True)
        o_attn_pool = attn_o.mean(dim=2, keepdim=True)

        overlap = a_attn_pool * o_attn_pool
        bias_e = F.softmax(overlap, dim=-1)
        bias_d = 1.0 - bias_e

        bias_e_full = bias_e.expand(-1, -1, self.e_q, -1)
        bias_d_full = bias_d.expand(-1, -1, self.d_q, -1)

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

        mask[:, a_start:a_end, a_start:a_end] = True
        mask[:, a_start:a_end, o_start:o_end] = True
        mask[:, o_start:o_end, a_start:a_end] = True
        mask[:, o_start:o_end, o_start:o_end] = True
        mask[:, e_start:e_end, a_start:a_end] = True
        mask[:, e_start:e_end, o_start:o_end] = True
        mask[:, e_start:e_end, e_start:e_end] = True
        mask[:, d_start:, :] = True

        x = self.self_attn(query, query, query, mask, normalized=True)[0]
        query = self.add_norm1(query, x)

        q_a = query[:, a_start:a_end, :]
        q_o = query[:, o_start:o_end, :]
        q_e = query[:, e_start:e_end, :]
        q_d = query[:, d_start:d_end, :]

        x_a, attn_a = self.cross_attn_a(q_a, feat, feat)
        x_o, attn_o = self.cross_attn_o(q_o, feat, feat)
        x_ao = torch.cat([x_a, x_o], dim=1)

        a_attn_pool = attn_a.mean(dim=2, keepdim=True)
        o_attn_pool = attn_o.mean(dim=2, keepdim=True)

        overlap = a_attn_pool * o_attn_pool
        bias_e = F.softmax(overlap, dim=-1)
        bias_d = 1.0 - bias_e

        bias_e_full = bias_e.expand(-1, -1, self.e_q, -1)
        bias_d_full = bias_d.expand(-1, -1, self.d_q, -1)

        x_e = self.cross_attn_e(q_e, feat, feat, bias=bias_e_full)[0]
        x_d = self.cross_attn_d(q_d, feat, feat, bias=bias_d_full)[0]

        x_cross = torch.cat([x_ao, x_e, x_d], dim=1)
        query = self.add_norm2(query, x_cross)
        query = self.ffn(query)
        return query


def topk_mask_from_weight(weight, k):
    _, topk_idx = torch.topk(weight, k, dim=-1)
    mask = torch.zeros_like(weight)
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

        mask[:, a_start:a_end, a_start:a_end] = True
        mask[:, a_start:a_end, o_start:o_end] = True
        mask[:, o_start:o_end, a_start:a_end] = True
        mask[:, o_start:o_end, o_start:o_end] = True
        mask[:, e_start:e_end, a_start:a_end] = True
        mask[:, e_start:e_end, o_start:o_end] = True
        mask[:, e_start:e_end, e_start:e_end] = True
        mask[:, d_start:, :] = True

        x = self.self_attn(query, query, query, mask, normalized=True)[0]
        query = self.add_norm1(query, x)

        q_a = query[:, a_start:a_end, :]
        q_o = query[:, o_start:o_end, :]
        q_e = query[:, e_start:e_end, :]
        q_d = query[:, d_start:d_end, :]

        x_a, attn_a = self.cross_attn_a(q_a, feat, feat)
        x_o, attn_o = self.cross_attn_o(q_o, feat, feat)
        x_ao = torch.cat([x_a, x_o], dim=1)

        a_attn_pool = attn_a.mean(dim=2, keepdim=True)
        o_attn_pool = attn_o.mean(dim=2, keepdim=True)

        overlap = a_attn_pool * o_attn_pool
        interest_weight = F.softmax(overlap, dim=-1)
        avg_interest = interest_weight.mean(dim=1)

        K = 16
        K = min(K, feat.shape[1])
        mask_e = topk_mask_from_weight(avg_interest, k=K)
        mask_e = mask_e.repeat(1, q_e.shape[1], 1)

        comp_weight = 1.0 - interest_weight
        avg_comp = comp_weight.mean(dim=1)

        mask_d = topk_mask_from_weight(avg_comp, k=K)
        mask_d = mask_d.repeat(1, q_d.shape[1], 1)

        x_e = self.cross_attn_e(q_e, feat, feat, mask=mask_e)[0]
        x_d = self.cross_attn_d(q_d, feat, feat, mask=mask_d)[0]

        x_cross = torch.cat([x_ao, x_e, x_d], dim=1)
        query = self.add_norm2(query, x_cross)
        query = self.ffn(query)
        return query