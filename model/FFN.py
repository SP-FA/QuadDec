import torch
from torch import nn
from torch.nn import functional as F

if torch.__version__ >= "2.0":
    from torch.amp import autocast
else:
    from torch.cuda.amp import autocast


class AddNorm(nn.Module):
    def __init__(self, dim, dropout=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x1, x2):
        x1 = x1 + self.dropout(x2)
        x1 = self.norm(x1)
        return x1


class FeedForwardNetwork(nn.Module):
    """Two-layer MLP; residual/add-norm is applied by the caller (AddNorm)."""
    def __init__(self, dim, dim_ffn, dropout=0.1, activation="relu"):
        super().__init__()
        self.linear1 = nn.Linear(dim, dim_ffn)
        self.activation = _get_activation(activation)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_ffn, dim)

    def forward(self, x):
        with autocast(device_type="cuda", enabled=False):
            x = self.activation(self.linear1(x))
            x = self.dropout(x)
            x = self.linear2(x)
        return x


class PredictHead(nn.Module):
    def __init__(self, dim, hidden_mult=2, dropout=0.2):
        super().__init__()
        hidden = dim * hidden_mult
        self.linear1 = nn.Linear(dim, hidden)
        self.linear2 = nn.Linear(hidden, dim)
        self.relu = nn.ReLU()
        self.norm = nn.BatchNorm1d(hidden)
        self.drop = nn.Dropout(p=dropout)

    def forward(self, x):
        """
        Args:
            x (torch.tensor): [B, N, C] 或 [B, C]

        Returns:
            torch.tensor: [B, C]
        """
        x = self.linear1(x)
        x = self.relu(self.norm(x))
        x = self.drop(x)
        x = self.linear2(x)
        return x


def _get_activation(activation):
    if   activation == "relu": return F.relu
    elif activation == "gelu": return F.gelu
    elif activation == "silu": return F.silu
    elif activation == "glu":  return F.glu
    else: raise ValueError(f"Unsupported activation: {activation}")
