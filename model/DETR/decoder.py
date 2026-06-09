import torch
from torch import nn
import torch.nn.functional as F

from utils.misc import clone_layers
from model.FFN import FeedForwardNetwork, AddNorm
from model.attention import MultiHeadAttention


class DETRDecoderBlock(nn.Module):
    def __init__(
        self,
        dim=512,
        dim_ffn=1024,
        dropout=0.1,
        activation="relu",
        n_heads=8,
    ):
        super().__init__()
        self.cross_attn = MultiHeadAttention(dim, n_heads, dropout)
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

        mask = torch.zeros(B, N, N, dtype=torch.bool, device=query.device)
        # # a
        # mask[:, 0 , 0 ] = True
        # mask[:, 0 , 3:] = True
        # # o
        # mask[:, 1 , 1 ] = True
        # mask[:, 1 , 3:] = True
        # # epsilon
        # mask[:, 2 , : ] = True
        # # delta
        # mask[:, 3:, 3:] = True

        # a
        mask[:, 0 , 0] = True
        mask[:, 0 , 1] = True
        # o
        mask[:, 1 , 0] = True
        mask[:, 1 , 1] = True
        # epsilon
        mask[:, 2 , 0] = True
        mask[:, 2 , 1] = True
        mask[:, 2 , 2] = True
        # delta
        mask[:, 3:, :] = True

        x = self.self_attn(query, query, query, mask, normalized=True)[0]
        query = self.add_norm1(query, x)

        # 分离 query
        q_a = query[:, 0:1, :]
        q_o = query[:, 1:2, :]
        q_e = query[:, 2:3, :]
        q_d = query[:, 3: , :]

        # o 和 a 的普通 cross-attention，同时获取注意力图
        x_a, attn_a = self.cross_attn(q_a, feat, feat)
        x_o, attn_o = self.cross_attn(q_o, feat, feat)

        overlap = attn_a * attn_o
        interest_weight = F.softmax(overlap, dim=-1)   # [B, h, 1, M]
        # 对 head 维度平均，用于选 TopK
        avg_interest = interest_weight.mean(dim=1)     # [B, 1, M]

        # 取 TopK，得到 mask_e [B, 1, M]，其中 1 表示允许注意的 token
        K = 16  # 超参数，按需调整
        K = min(K, feat.shape[1])
        mask_e = topk_mask_from_weight(avg_interest, k=K)   # [B, 1, M]

        # 互补：直接用 1 - interest_weight 再平均
        comp_weight = 1.0 - interest_weight
        avg_comp = comp_weight.mean(dim=1)

        N_d = q_d.shape[1]
        avg_comp_rep = avg_comp.repeat(1, N_d, 1)
        mask_d = topk_mask_from_weight(avg_comp.repeat(1, q_d.shape[1], 1), k=K)  # [B, N_d, M]
        
        x_e = self.cross_attn(q_e, feat, feat, mask=mask_e)[0]
        x_d = self.cross_attn(q_d, feat, feat, mask=mask_d)[0]
        
        x_cross = torch.cat([x_a, x_o, x_e, x_d], dim=1)  # [B, N, C]
        query = self.add_norm2(query, x_cross)
        query = self.ffn(query)
        return query


class DETRDecoder(nn.Module):
    def __init__(
        self, 
        dim=512,
        dim_ffn=1024,
        dropout=0.1,
        activation="relu",
        n_heads=8, 
        num_layers=6,
        num_query=13,
    ):
        super().__init__()
        self.query = nn.Embedding(num_query, dim)

        decoder_layer = DETRDecoderBlock(
            dim,
            dim_ffn,
            dropout,
            activation,
            n_heads,
        )
        self.layers = clone_layers(decoder_layer, num_layers)

        dim = decoder_layer.cross_attn.dim
        self.norm = nn.LayerNorm(dim)
    
    def forward(self, feat):
        feat = feat.detach()
        B = feat.shape[0]
        x = self.query.weight
        x = x.unsqueeze(0).expand(B, -1, -1)

        intermediate = []
        for layer in self.layers:
            x = layer(feat, x)
            intermediate.append(self.norm(x))
        intermediate = torch.stack(intermediate)
        return intermediate


def topk_mask_from_weight(weight, k):
    """
    weight: [B, h, Nq, M]  (未归一化的权重或概率)
    返回: mask [B, Nq, M]  (已处理 head 维度，取 mean 或 max 后选 topk)
    """
    # 获取 topk 索引
    _, topk_idx = torch.topk(weight, k, dim=-1)   # [B, Nq, K]
    mask = torch.zeros_like(weight)               # [B, Nq, M]
    mask.scatter_(-1, topk_idx, 1.0)
    return mask
