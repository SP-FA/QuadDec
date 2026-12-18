import torch.nn.functional as F
from torch import nn


class SafeBatchNorm1d(nn.BatchNorm1d):
    """``BatchNorm1d`` that tolerates a batch of size 1 in training mode.

    ``nn.BatchNorm1d`` raises ``Expected more than 1 value per channel`` when
    ``N == 1`` and ``self.training`` is True, because the batch variance is
    undefined.  For that single case fall back to the running statistics
    (the same computation as eval mode): the forward/backward stay
    well-defined and the running statistics are not updated from one sample.
    """

    def forward(self, x):
        if self.training and x.dim() >= 2 and x.shape[0] == 1:
            return F.batch_norm(
                x,
                self.running_mean,
                self.running_var,
                self.weight,
                self.bias,
                training=False,
                momentum=0.0,
                eps=self.eps,
            )
        return super().forward(x)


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
        self.norm = SafeBatchNorm1d(hidden)
        self.drop = nn.Dropout(p=dropout)

    def forward(self, x):
        x = self.linear1(x)
        x = self.relu(self.norm(x))
        x = self.drop(x)
        x = self.linear2(x)
        return x
