"""Encode dataset vocabulary strings with frozen CLIP text tower (once per run)."""

from typing import Any, Dict, List, Tuple

import torch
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
    B: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    attrs: List[str] = vocabulary["attr"]["id2str"]
    objs: List[str] = vocabulary["obj"]["id2str"]
    pairs: List[Tuple[str, str]] = vocabulary["pair"]["id2str"]

    texts_a = [_prompt_attr(a) for a in attrs]
    texts_o = [_prompt_obj(o) for o in objs]
    texts_c = [_prompt_pair(a, o) for a, o in pairs]

    clip.eval()
    clip.to(D)

    t_a = _encode_text_list(clip, texts_a, D, B)
    t_o = _encode_text_list(clip, texts_o, D, B)
    t_c = _encode_text_list(clip, texts_c, D, B)
    return t_a, t_o, t_c


def build_and_sync_vocab_text_embeddings(
    clip: torch.nn.Module,
    vocabulary: Dict[str, Any],
    dim: int,
    rank: int,
    world_size: int,
    B: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Rank 0 encodes the full vocabulary with CLIP; all ranks receive the same tensors
    via broadcast (avoids world_size redundant encodings)
    """
    D = torch.device(f"cuda:{rank}")
    na = len(vocabulary["attr"]["id2str"])
    no = len(vocabulary["obj" ]["id2str"])
    np = len(vocabulary["pair"]["id2str"])

    t_attr = torch.empty(na, dim, dtype=torch.float32, device=D)
    t_obj  = torch.empty(no, dim, dtype=torch.float32, device=D)
    t_pair = torch.empty(np, dim, dtype=torch.float32, device=D)

    if rank == 0:
        t_a, t_o, t_c = encode_vocabulary_with_clip(
            clip, vocabulary, D=D, B=B
        )
        t_attr.copy_(t_a)
        t_obj.copy_(t_o)
        t_pair.copy_(t_c)

    if world_size > 1 and dist.is_available() and dist.is_initialized():
        dist.broadcast(t_attr, src=0)
        dist.broadcast(t_obj, src=0)
        dist.broadcast(t_pair, src=0)

    return t_attr, t_obj, t_pair
