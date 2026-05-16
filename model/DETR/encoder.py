from torch  import nn
import torch.nn.functional as F

from utils.misc import clone_layers
from model.FFN import FeedForwardNetwork, AddNorm
from model.attention import MultiHeadAttention


class DETREncoderBlock(nn.Module):
    def __init__(
        self,
        dim=512,
        dim_ffn=1024,
        dropout=0.1,
        activation="relu",
        n_heads=8,
    ):
        super().__init__()
        self.self_attn = MultiHeadAttention(dim, n_heads, dropout)
        self.add_norm = AddNorm(dim, dropout)
        self.ffn = FeedForwardNetwork(dim, dim_ffn, dropout, activation)

    def forward(self, x):
        x2 = self.self_attn(x, x, x)[0]
        x = self.add_norm(x, x2)
        x = self.ffn(x)
        return x


class DETREncoder(nn.Module):
    def __init__(
        self, 
        dim=512,
        dim_ffn=1024,
        dropout=0.1,
        activation="relu",
        n_heads=8, 
        num_layers=6,
    ):
        super().__init__()
        encoder_layer = DETREncoderBlock(
            dim,
            dim_ffn,
            dropout,
            activation,
            n_heads,
        )
        self.layers = clone_layers(encoder_layer, num_layers)

    def forward(self, x):
        """返回未被归一化的特征图"""
        for layer in self.layers: x = layer(x)
        return x
