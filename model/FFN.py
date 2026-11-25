from torch import nn


class PredictHead(nn.Module):
    """Two-layer MLP prediction head.

    Input is expected to be ``[B, C]`` (``BatchNorm1d`` normalises the feature
    dimension); the returned tensor is ``[B, C]``.
    """
    def __init__(self, dim, hidden_mult=2, dropout=0.2):
        super().__init__()
        hidden = dim * hidden_mult
        self.linear1 = nn.Linear(dim, hidden)
        self.linear2 = nn.Linear(hidden, dim)
        self.relu = nn.ReLU()
        self.norm = nn.BatchNorm1d(hidden)
        self.drop = nn.Dropout(p=dropout)

    def forward(self, x):
        x = self.linear1(x)
        x = self.relu(self.norm(x))
        x = self.drop(x)
        x = self.linear2(x)
        return x
