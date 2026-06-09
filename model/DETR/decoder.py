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

        q_a = query[:, 0:1, :]   # [B, 1, C]
        q_o = query[:, 1:2, :]   # [B, 1, C]
        q_e = query[:, 2:3, :]   # [B, 1, C]
        q_d = query[:, 3: , :]   # [B, 10, C]

        # 2.1 o 和 a：无限制地与全部 token 交互
        x_a, attn_a = self.cross_attn(q_a, feat, feat)
        x_o, attn_o = self.cross_attn(q_o, feat, feat)

        # 2.2 构造重叠注意力图：用于限制 ε
        # 这里用逐 head 的最小值，表示“o 和 a 共同关注”的区域
        overlap_attn = torch.min(attn_a, attn_o)  # [B, num_heads, 1, M]
        # 重新归一化，使其成为概率分布
        overlap_attn = overlap_attn / (overlap_attn.sum(dim=-1, keepdim=True) + 1e-8)

        # 2.3 ε 的 cross-attention 被限制在重叠区域内
        # 做法：计算原始 attn logits，加上 overlap_attn 的对数作为 bias
        # 这样只能关注原本就重叠的区域，但保留了一些自由度
        # 计算偏置 bias，温度可调
        # TODO: 改成可学习的
        temp = 0.5
        bias = torch.log(overlap_attn.clamp(min=1e-6)) * temp  # [B, h, 1, M]
        x_e = self.cross_attn(q_e, feat, feat, bias=bias)[0]

        # 2.4 δ 关注被 o,a 忽略的区域
        # 互补注意力图 = 1 - max(attn_a, attn_o)  (取 max 表示凡是被任一个关注的都算“已被覆盖”)
        ignore_attn = 1.0 - torch.max(attn_a, attn_o)  # [B, num_heads, 1, M]
        ignore_attn = ignore_attn / (ignore_attn.sum(dim=-1, keepdim=True) + 1e-8)
        bias_delta = torch.log(ignore_attn.clamp(min=1e-6)) * temp
        x_d = self.cross_attn(q_d, feat, feat, bias=bias_delta)[0]

        # ---- 3. 合并输出 ----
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

