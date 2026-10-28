import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from model.FFN import AddNorm, FeedForwardNetwork


# ---------------------------------------------------------------------------
# 标准 Attention
# ---------------------------------------------------------------------------
class Attention(nn.Module):
    def __init__(self, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, q, k, v, mask=None, normalized=False, bias=None):
        """
        Args:
            q: [B, n_heads, N, C]
            k: [B, n_heads, N, C]
            v: [B, n_heads, N, C]
            mask: [B, 1, N, N] or [B, N, N]
        Returns:
            output: 注意力输出 [B, n_heads, N, C]
            attn: 注意力权重 [B, n_heads, N, N]
        """
        _, _, C, _ = q.shape
        if normalized: scores = torch.matmul(q, k.transpose(-2, -1))
        else:          scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(C)
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        if bias is not None:
            scores = scores + bias

        attn = self.dropout(F.softmax(scores, dim=-1))
        output = torch.matmul(attn, v)
        return output, scores


# ---------------------------------------------------------------------------
# Slot Attention：在 query 维度做 softmax 竞争
# ---------------------------------------------------------------------------
class Attention_SlotCompetition(nn.Module):
    """
    Slot Attention 风格：先 query 维度 softmax（query 间竞争），
    再 key 维度归一化。使不同 query 被迫关注不同区域。
    """
    def __init__(self, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(self, q, k, v, mask=None, bias=None):
        """
        Args:
            q: [B, n_heads, N_q, C]
            k: [B, n_heads, M, C]
            v: [B, n_heads, M, C]
            mask: 可选，bool [B, 1, N_q, M] True=attend
            bias: 可选，[B, n_heads, N_q, M] multiplicative prior
        """
        C = q.shape[-1]
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(C)

        if mask is not None:
            scores = scores.masked_fill(~mask, -1e9)

        if bias is not None:
            scores = scores * bias

        # ★ 核心：query 维度 softmax → query 间竞争
        attn = F.softmax(scores, dim=2)  # [B, h, N_q, M]
        # 再在 key 维度归一化（Slot Attention 标配第二步）
        attn = attn / (attn.sum(dim=-1, keepdim=True) + 1e-8)

        attn = self.dropout(attn)
        output = torch.matmul(attn, v)
        return output, attn


class MultiHeadAttention(nn.Module):
    def __init__(self, dim, n_heads, dropout=0.1):
        super().__init__()
        assert dim % n_heads == 0, f"dim ({dim}) 必须能被 n_heads ({n_heads}) 整除"
        
        self.dim = dim
        self.n_heads = n_heads
        self.d_heads = dim // n_heads
        
        self.Q = nn.Linear(dim, dim)
        self.K = nn.Linear(dim, dim)
        self.V = nn.Linear(dim, dim)

        self.attention = Attention(dropout)

        self.linear = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, q, k, v, mask=None, normalized=False, bias=None):
        """
        Args:
            q: [B, N, C]
            k: [B, N, C]
            v: [B, N, C]
            mask: [B, N, N]
            normalized: 是否使用归一化的点积注意力
            bias: [B, n_heads, N, M] 或可广播形状，加到 softmax 前

        Returns:
            output: 注意力输出 [B, N, C]
            attn: 注意力权重 [B, n_heads, N, N]
        """
        B = q.shape[0]
        q = self.Q(q).view(B, -1, self.n_heads, self.d_heads).transpose(1, 2)  # [B, n_heads, N, d_heads]
        k = self.K(k).view(B, -1, self.n_heads, self.d_heads).transpose(1, 2)
        v = self.V(v).view(B, -1, self.n_heads, self.d_heads).transpose(1, 2)
        
        if mask is not None: mask = mask.unsqueeze(1)
        output, attn = self.attention(q, k, v, mask, normalized, bias)
        
        output = output.transpose(1, 2).contiguous().view(B, -1, self.dim)  # [B, N, C]
        
        output = self.linear(output)
        output = self.dropout(output)
        return output, attn


# ---------------------------------------------------------------------------
# 带 Slot Attention 竞争的多头注意力包装
# ---------------------------------------------------------------------------
class MultiHeadSlotAttention(nn.Module):
    """与 MultiHeadAttention 接口一致，但使用 Slot Attention 竞争机制"""
    def __init__(self, dim, n_heads, dropout=0.1):
        super().__init__()
        assert dim % n_heads == 0
        self.dim = dim
        self.n_heads = n_heads
        self.d_heads = dim // n_heads

        self.Q = nn.Linear(dim, dim)
        self.K = nn.Linear(dim, dim)
        self.V = nn.Linear(dim, dim)

        self.attention = Attention_SlotCompetition(dropout)

        self.linear = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, q, k, v, mask=None, bias=None):
        B = q.shape[0]
        q = self.Q(q).view(B, -1, self.n_heads, self.d_heads).transpose(1, 2)
        k = self.K(k).view(B, -1, self.n_heads, self.d_heads).transpose(1, 2)
        v = self.V(v).view(B, -1, self.n_heads, self.d_heads).transpose(1, 2)

        if mask is not None:
            mask = mask.unsqueeze(1)  # [B, 1, N, M]

        output, attn = self.attention(q, k, v, mask, bias)

        output = output.transpose(1, 2).contiguous().view(B, -1, self.dim)
        output = self.linear(output)
        output = self.dropout(output)
        return output, attn


# ---------------------------------------------------------------------------
# 以下为原有变体（保留，不做改动）
# ---------------------------------------------------------------------------

class Attention_PostSoftmax(nn.Module):
    def __init__(self, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, q, k, v, mask=None, normalized=False, bias=None):
        """
        Args:
            q: [B, n_heads, N, C]
            k: [B, n_heads, N, C]
            v: [B, n_heads, N, C]
            mask: [B, 1, N, N] or [B, N, N]
        Returns:
            output: 注意力输出 [B, n_heads, N, C]
            attn: 注意力权重 [B, n_heads, N, N]
        """
        _, _, C, _ = q.shape
        if normalized: scores = torch.matmul(q, k.transpose(-2, -1))
        else:          scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(C)
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        attn = F.softmax(scores, dim=-1)

        if bias is not None:
            attn = attn * bias
            attn = attn / (attn.sum(dim=-1, keepdim=True) + 1e-8)

        attn = self.dropout(attn)
        output = torch.matmul(attn, v)
        return output, attn


class Attention_PreSoftmax(nn.Module):
    def __init__(self, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, q, k, v, mask=None, normalized=False, bias=None):
        """
        Args:
            q: [B, n_heads, N, C]
            k: [B, n_heads, N, C]
            v: [B, n_heads, N, C]
            mask: [B, 1, N, N] or [B, N, N]
        Returns:
            output: 注意力输出 [B, n_heads, N, C]
            attn: 注意力权重 [B, n_heads, N, N]
        """
        _, _, C, _ = q.shape
        if normalized: scores = torch.matmul(q, k.transpose(-2, -1))
        else:          scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(C)
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        if bias is not None:
            scores = scores * bias

        attn = self.dropout(F.softmax(scores, dim=-1))
        output = torch.matmul(attn, v)
        return output, attn


class AttentionBlock(nn.Module):
    def __init__(self, dim, n_heads, dropout=0.1):
        super().__init__()
        self.attn = MultiHeadAttention(dim, n_heads, dropout)
        self.ffn = FeedForwardNetwork(dim, dim * 4, dropout)
        self.addnorm1 = AddNorm(dim, dropout)
        self.addnorm2 = AddNorm(dim, dropout)

    def forward(self, q, k, v, mask=None, normalized=False, bias=None):
        x2, attn = self.attn(q, k, v, mask, normalized, bias)
        x = self.addnorm1(q, x2)
        x2 = self.ffn(x)
        x = self.addnorm2(x, x2)
        return x, attn

