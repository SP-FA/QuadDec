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

        overlap = attn_a * attn_o  # 逐元素乘
        bias = F.softmax(overlap, dim=-1)  # 重新归一化为概率分布
        
        # ε 使用受限注意力 (post-mul)
        x_e = self.cross_attn(q_e, feat, feat, bias=bias)[0]


        bias_delta = 1.0 - bias
        x_d = self.cross_attn(q_d, feat, feat, bias=bias_delta)[0]

        x_cross = torch.cat([x_a, x_o, x_e, x_d], dim=1)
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

