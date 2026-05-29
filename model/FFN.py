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
    def __init__(self, dim, dim_ffn, dropout=0.1, activation="relu"):
        super().__init__()
        self.linear1 = nn.Linear(dim, dim_ffn)
        self.activation = _get_activation(activation)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_ffn, dim)
        self.add_norm = AddNorm(dim, dropout)
    
    def forward(self, x):
        with autocast(device_type="cuda", enabled=False):
            x2 = self.activation(self.linear1(x))
            x2 = self.dropout(x2)
            x2 = self.linear2(x2)
        x = self.add_norm(x, x2)
        return x


class PredictHead(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.linear1 = nn.Linear(dim, dim)
        self.linear2 = nn.Linear(dim, dim)
        self.relu = nn.ReLU()
        self.norm = nn.LayerNorm(dim)

        self.pool = nn.Sequential(
            nn.Linear(dim, dim),
            nn.Tanh(),
            nn.Linear(dim, 1)
        )
    
    def forward(self, x):
        """
        Args:
            x (torch.tensor): [B, N, C] 或 [B, C]

        Returns:
            torch.tensor: [B, 1, C]
        """
        if x.dim() == 2: x = x.unsqueeze(1)
        N = x.shape[1]

        x = self.relu(self.linear1(x))
        x = self.norm(x)
        x = self.linear2(x)
        x = F.normalize(x, dim=-1)

        if N != 1:
            scores = self.pool(x)
            w = F.softmax(scores, dim=1)
            x = torch.sum(w * x, dim=1, keepdim=True)
        return x


def _get_activation(activation):
    if   activation == "relu": return F.relu
    elif activation == "gelu": return F.gelu
    elif activation == "silu": return F.silu
    elif activation == "glu":  return F.glu
    else: raise ValueError(f"Unsupported activation: {activation}")
