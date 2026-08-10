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
        self.object_cross_attention = MultiHeadAttention(dim, n_heads, dropout)
        self.attribute_cross_attention = MultiHeadAttention(dim, n_heads, dropout)
        self.interaction_cross_attention = MultiHeadAttention(dim, n_heads, dropout)

        self.object_norm = AddNorm(dim, dropout)
        self.attribute_norm = AddNorm(dim, dropout)
        self.interaction_norm = AddNorm(dim, dropout)
        self.object_ffn = FeedForwardNetwork(dim, dim_ffn, dropout, activation)
        self.attribute_ffn = FeedForwardNetwork(dim, dim_ffn, dropout, activation)
        self.interaction_ffn = FeedForwardNetwork(dim, dim_ffn, dropout, activation)

        self.object_to_attribute = nn.Sequential(
            nn.Linear(dim, dim), nn.LayerNorm(dim), nn.GELU(), nn.Linear(dim, dim)
        )
        self.primitive_to_interaction = nn.Sequential(
            nn.Linear(2 * dim, dim), nn.LayerNorm(dim), nn.GELU(), nn.Linear(dim, dim)
        )

    def forward(self, patches, object_query, attribute_query, interaction_query, return_attention=False):
        object_update, object_attention = self.object_cross_attention(
            object_query, patches, patches
        )
        object_query = self.object_ffn(self.object_norm(object_query, object_update))

        # Attribute appearance is object-dependent, while both branches can
        # legitimately draw evidence from the same target patches.
        conditioned_attribute = attribute_query + self.object_to_attribute(object_query)
        attribute_update, attribute_attention = self.attribute_cross_attention(
            conditioned_attribute, patches, patches
        )
        attribute_query = self.attribute_ffn(
            self.attribute_norm(conditioned_attribute, attribute_update)
        )

        primitive_context = self.primitive_to_interaction(
            torch.cat([attribute_query, object_query], dim=-1)
        )
        conditioned_interaction = interaction_query + primitive_context
        interaction_update, interaction_attention = self.interaction_cross_attention(
            conditioned_interaction, patches, patches
        )
        interaction_query = self.interaction_ffn(
            self.interaction_norm(conditioned_interaction, interaction_update)
        )

        if return_attention:
            return (
                object_query,
                attribute_query,
                interaction_query,
                {
                    "object": object_attention,
                    "attribute": attribute_attention,
                    "interaction": interaction_attention,
                },
            )
        return object_query, attribute_query, interaction_query


class ConditionalEvidenceDecoder(nn.Module):
    """Three single-query experts with shared-support conditional routing."""

    def __init__(self, dim, dim_ffn, dropout, activation, n_heads, num_layers):
        super().__init__()
        self.object_query = nn.Embedding(1, dim)
        self.attribute_query = nn.Embedding(1, dim)
        self.interaction_query = nn.Embedding(1, dim)
        self.global_to_object = nn.Linear(dim, dim)

        block = ConditionalEvidenceBlock(dim, dim_ffn, dropout, activation, n_heads)
        self.layers = clone_layers(block, num_layers)
        self.norm = nn.LayerNorm(dim)

    def forward(self, patches, image_global=None, return_attention=False):
        batch_size = patches.shape[0]
        if image_global is None:
            image_global = patches.mean(dim=1)

        object_query = self.object_query.weight.unsqueeze(0).expand(batch_size, -1, -1)
        object_query = object_query + self.global_to_object(image_global).unsqueeze(1)
        attribute_query = self.attribute_query.weight.unsqueeze(0).expand(batch_size, -1, -1)
        interaction_query = self.interaction_query.weight.unsqueeze(0).expand(batch_size, -1, -1)

        attention = []
        for layer in self.layers:
            if return_attention:
                object_query, attribute_query, interaction_query, layer_attention = layer(
                    patches, object_query, attribute_query, interaction_query, return_attention=True
                )
                attention.append(layer_attention)
            else:
                object_query, attribute_query, interaction_query = layer(
                    patches, object_query, attribute_query, interaction_query
                )

        # Keep [attribute, object, interaction] ordering for downstream code.
        output = torch.cat([attribute_query, object_query, interaction_query], dim=1)
        output = self.norm(output)
        if return_attention:
            return output, attention
        return output
