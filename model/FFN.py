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
        # self.add_norm = AddNorm(dim, dropout)
    
    def forward(self, x):
        with autocast(device_type="cuda", enabled=False):
            x2 = self.activation(self.linear1(x))
            x2 = self.dropout(x2)
            x2 = self.linear2(x2)
        # x = self.add_norm(x, x2)
        return x


class PredictHead(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.linear1 = nn.Linear(dim, dim * 2)
        self.linear2 = nn.Linear(dim * 2, dim)
        self.relu = nn.ReLU()
        self.norm = nn.BatchNorm1d(dim * 2)
        self.drop = nn.Dropout(p=0.2)
        # self.norm = nn.LayerNorm(dim)

        # self.pool = nn.Sequential(
        #     nn.Linear(dim, dim),
        #     nn.Tanh(),
        #     nn.Linear(dim, 1)
        # )
    
    def forward(self, x):
        """
        Args:
            x (torch.tensor): [B, N, C] 或 [B, C]

        Returns:
            torch.tensor: [B, C]
        """
        # if x.dim() == 2: x = x.unsqueeze(1)

        x = self.linear1(x)
        x = self.relu(self.norm(x))
        x = self.drop(x)
        x = self.linear2(x)

        # if N != 1:
        #     scores = self.pool(x)
        #     w = F.softmax(scores, dim=1)
        #     x = torch.sum(w * x, dim=1, keepdim=True)
        return x


class FeatureDisentangleNet(nn.Module):
    def __init__(self, dim):
        super().__init__()
        # 共享编码器：输入是三个向量拼接
        self.encoder = nn.Sequential(
            nn.Linear(3 * dim, dim),
            nn.LayerNorm(dim),
            nn.ReLU(),
            nn.Linear(dim, dim)
        )
        # 四个解耦头
        self.a_head = nn.Linear(dim, dim)
        self.o_head = nn.Linear(dim, dim)
        self.delta_head = nn.Linear(dim, dim)
        self.eps_head = nn.Linear(dim, dim)

    def forward(self, t_a, t_o, t_c):
        # 输入拼接
        x = torch.cat([t_a, t_o, t_c], dim=-1)
        shared_feat = self.encoder(x)
        # 解耦四个特征
        a = self.a_head(shared_feat)
        o = self.o_head(shared_feat)
        delta = self.delta_head(shared_feat)
        epsilon = self.eps_head(shared_feat)
        return a, o, delta, epsilon
    

def _get_activation(activation):
    if   activation == "relu": return F.relu
    elif activation == "gelu": return F.gelu
    elif activation == "silu": return F.silu
    elif activation == "glu":  return F.glu
    else: raise ValueError(f"Unsupported activation: {activation}")
