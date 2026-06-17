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

    def forward(self, x, return_attn=False):
        x2, attn_weights = self.self_attn(x, x, x)
        x = self.add_norm(x, x2)
        x = self.ffn(x)
        if return_attn:
            return x, attn_weights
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

    def forward(self, x, return_attention=False):
        """
        返回未被归一化的特征图。
        return_attention=True 时返回 (output, attn_list)
        """
        attn_list = []
        for layer in self.layers:
            if return_attention:
                x, attn = layer(x, return_attn=True)
                attn_list.append(attn)
            else:
                x = layer(x)
        if return_attention:
            return x, attn_list
        return x