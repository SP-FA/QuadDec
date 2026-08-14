"""Conditional evidence decoder for compositional zero-shot learning.

Unlike DETR-style query sets, this decoder uses one query for each semantic
responsibility.  Attribute and object evidence may use the same image patches;
the attribute query is conditioned on the extracted object evidence instead of
being forced to occupy a different spatial region.
"""

from __future__ import annotations

import torch
from torch import nn

from model.FFN import AddNorm, FeedForwardNetwork
from model.attention import MultiHeadAttention
from utils.misc import clone_layers


class ConditionalEvidenceBlock(nn.Module):
    """One object -> attribute -> interaction evidence-routing stage."""

    def __init__(self, dim, dim_ffn, dropout, activation, n_heads):
        super().__init__()
        self.cross_attn_o = MultiHeadAttention(dim, n_heads, dropout)
        self.cross_attn_a = MultiHeadAttention(dim, n_heads, dropout)
        self.cross_attn_c = MultiHeadAttention(dim, n_heads, dropout)

        self.add_norm_o = AddNorm(dim, dropout)
        self.add_norm_a = AddNorm(dim, dropout)
        self.add_norm_c = AddNorm(dim, dropout)

        self.ffn_o = FeedForwardNetwork(dim, dim_ffn, dropout, activation)
        self.ffn_a = FeedForwardNetwork(dim, dim_ffn, dropout, activation)
        self.ffn_c = FeedForwardNetwork(dim, dim_ffn, dropout, activation)

        self.o2a = nn.Sequential(
            nn.Linear(dim, dim), 
            nn.LayerNorm(dim), 
            nn.GELU(), 
            nn.Linear(dim, dim)
        )
        self.ao2c = nn.Sequential(
            nn.Linear(2 * dim, dim), 
            nn.LayerNorm(dim), 
            nn.GELU(), 
            nn.Linear(dim, dim)
        )

    def forward(self, patches, o_query, a_query, c_query, return_attention=False):
        x_o, attn_o = self.cross_attn_o(o_query, patches, patches)
        o_query = self.ffn_o(self.add_norm_o(o_query, x_o))

        # Attribute appearance is object-dependent, while both branches can
        # legitimately draw evidence from the same target patches.
        conditioned_a = a_query + self.o2a(o_query)
        x_a, attn_a = self.cross_attn_a(conditioned_a, patches, patches)
        a_query = self.ffn_a(self.add_norm_a(conditioned_a, x_a))

        ao_context = self.ao2c(torch.cat([a_query, o_query], dim=-1))
        conditioned_c = c_query + ao_context
        x_c, attn_c = self.cross_attn_c(conditioned_c, patches, patches)
        c_query = self.ffn_c(self.add_norm_c(conditioned_c, x_c))

        if return_attention:
            return (
                o_query,
                a_query,
                c_query,
                {
                    "object": attn_o,
                    "attribute": attn_a,
                    "interaction": attn_c,
                },
            )
        return o_query, a_query, c_query


class ConditionalEvidenceDecoder(nn.Module):
    """Three single-query experts with shared-support conditional routing."""

    def __init__(self, dim, dim_ffn, dropout, activation, n_heads, num_layers):
        super().__init__()
        self.o_query = nn.Embedding(1, dim)
        self.a_query = nn.Embedding(1, dim)
        self.c_query = nn.Embedding(1, dim)
        self.global2o = nn.Linear(dim, dim)

        block = ConditionalEvidenceBlock(dim, dim_ffn, dropout, activation, n_heads)
        self.layers = clone_layers(block, num_layers)
        self.norm = nn.LayerNorm(dim)

    def forward(self, patches, img_global=None, return_attention=False):
        batch_size = patches.shape[0]
        if img_global is None:
            img_global = patches.mean(dim=1)

        o_query = self.o_query.weight.unsqueeze(0).expand(batch_size, -1, -1)
        o_query = o_query + self.global2o(img_global).unsqueeze(1)
        a_query = self.a_query.weight.unsqueeze(0).expand(batch_size, -1, -1)
        c_query = self.c_query.weight.unsqueeze(0).expand(batch_size, -1, -1)

        attention = []
        for layer in self.layers:
            if return_attention:
                o_query, a_query, c_query, layer_attention = layer(
                    patches, o_query, a_query, c_query, return_attention=True
                )
                attention.append(layer_attention)
            else:
                o_query, a_query, c_query = layer(
                    patches, o_query, a_query, c_query
                )
                
        output = torch.cat([a_query, o_query, c_query], dim=1)
        output = self.norm(output)
        if return_attention:
            return output, attention
        return output
