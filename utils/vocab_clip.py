"""Encode dataset vocabulary strings with frozen CLIP text tower (once per run)."""
import copy
from typing import Any, Dict, List, Tuple

from dataset.base_dataset import BaseDataset

import torch
import torch.nn as nn
import torch.distributed as dist


def _prompt_attr(attr: str) -> str:
    return f"a photo of {attr}"


def _prompt_obj(obj: str) -> str:
    return f"a photo of {obj}"


def _prompt_pair(attr: str, obj: str) -> str:
    return f"a photo of {attr} {obj}"


@torch.no_grad()
def _encode_text_list(
    clip: torch.nn.Module,
    texts: List[str],
    D: torch.device,
    B: int,
) -> torch.Tensor:
    out_chunks: List[torch.Tensor] = []
    for i in range(0, len(texts), B):
        chunk = texts[i : i + B]
        cls, _ = clip.encode_text(chunk)
        out_chunks.append(cls.detach().float())
    return torch.cat(out_chunks, dim=0).to(D)


@torch.no_grad()
def encode_vocabulary_with_clip(
    clip: torch.nn.Module,
    vocabulary: Dict[str, Any],
    D: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Returns: 
        t_a: 属性归一化后的 cls token, [K_a, C]
        t_o: 对象归一化后的 cls token, [K_o, C]
        t_c: 组合归一化后的 cls token, [K_c, C]
    """
    clip.eval()
    clip.to(D)

    t_a = vocabulary["attr"]["id2str"]
    t_o = vocabulary["obj"]["id2str"]
    offset = len(t_a)

    token_ids, soft_a_o, a_ctx, o_ctx, c_ctx = clip.construct_soft_prompt(t_a, t_o)
    soft_a_o = nn.Parameter(soft_a_o)
    a_ctx = nn.Parameter(a_ctx)
    o_ctx = nn.Parameter(o_ctx)
    c_ctx = nn.Parameter(c_ctx)

    token_tensors = clip.construct_token_tensors(
        vocabulary["id_pair"],
        token_ids,
        soft_a_o,
        a_ctx, o_ctx, c_ctx,
        t_o,
        offset,
    )
    t_a = clip.encode_text(token_ids[1], token_tensors[1])
    t_o = clip.encode_text(token_ids[2], token_tensors[2])
    t_c = clip.encode_text(token_ids[0], token_tensors[0])
    return t_a, t_o, t_c


def build_and_sync_vocab_text_embeddings(
    clip: torch.nn.Module,
    dataset: BaseDataset,
    dim: int,
    rank: int,
    world_size: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Rank 0 encodes the full vocabulary with CLIP; all ranks receive the same tensors
    via broadcast (avoids world_size redundant encodings)
    """
    D = torch.device(f"cuda:{rank}")
    vocabulary = dataset.vocab
    na = len(vocabulary["attr"]["id2str"])
    no = len(vocabulary["obj" ]["id2str"])
    np = len(vocabulary["pair"]["id2str"])

    t_a = torch.empty(na, dim, dtype=torch.float32, device=D)
    t_o  = torch.empty(no, dim, dtype=torch.float32, device=D)
    t_c = torch.empty(np, dim, dtype=torch.float32, device=D)

    if rank == 0:
        t_a, t_o, t_c = encode_vocabulary_with_clip(clip, vocabulary, D=D)
        t_a.copy_(t_a)
        t_o.copy_(t_o)
        t_c.copy_(t_c)

    if world_size > 1 and dist.is_available() and dist.is_initialized():
        dist.broadcast(t_a, src=0)
        dist.broadcast(t_o, src=0)
        dist.broadcast(t_c, src=0)
    
    dataset.set_vocab_embeddings(t_a, t_o, t_c)
