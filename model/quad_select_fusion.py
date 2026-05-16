# import torch
# from torch import nn
# import torch.nn.functional as F

# from utils.misc import clone_layers
# from model.FFN import FeedForwardNetwork, AddNorm
# from model.attention import MultiHeadAttention


# class QSFBlock(nn.Moduule):
#     def __init__(
#         self,
#         dim=512,
#         dim_ffn=1024,
#         dropout=0.1,
#         activation="relu",
#         n_heads=8,
#     ):
#         super().__init__()
#         self.cross_attn = MultiHeadAttention(dim, n_heads, dropout)
#         self.add_norm = AddNorm(dim, dropout)

#         self.ffn = FeedForwardNetwork(dim, dim_ffn, dropout, activation)

#     def forward(self, a, o, epsilon, delta):
#         """
#         Args:
#             a: 纯 attribute 特征, [B, C, 1]
#             o: 纯 object 特征, [B, C, 1]
#             epsilon: 组合特征, [B, C, 1]
#             delta: 共享特征, [B, N, C]
#         """
#         q = torch.cat([a, o, epsilon], dim=-1)
#         q = F.normalize(q, dim=-1)
#         kv = torch.cat([a, o, epsilon, delta], dim=-1)
#         kv = F.normalize(kv, dim=-1)
#         B, _, N = kv.shape[-1]

#         mask = torch.zeros(B, 3, N, dtype=torch.bool, device=a.device)
#         # a
#         mask[:, 0, 0 ] = True
#         mask[:, 0, 3:] = True
#         # o
#         mask[:, 1, 1 ] = True
#         mask[:, 1, 3:] = True
#         # epsilon
#         mask[:, 2, : ] = True

#         x = self.cross_attn(q, kv, kv, mask, normalize=True)[0]
        
#         return res


# class QSF(nn.Module):
#     def __init__(
#         self,
#         dim=512,
#         dim_ffn=1024,
#         dropout=0.1,
#         activation="relu",
#         n_heads=8,
#     ):
        
