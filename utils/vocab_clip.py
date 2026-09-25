"""Encode dataset vocabulary strings with frozen CLIP text tower (once per run)."""
from typing import Any, Dict, Tuple

from dataset.base_dataset import BaseDataset

import torch
import torch.distributed as dist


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
    clip.to(D)
    # 复用 prompt 编码路径；use_amp=False 保持初始静态 buffer 的 fp32 语义，
    # 与 text_finetune_method 无关，仅作为评估/损失的回退词表。
    t_a, t_o, t_c = clip.encode_vocab_text_features(
        vocabulary["all_id_pair"], use_amp=False
    )
    return t_a.float(), t_o.float(), t_c.float()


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
    np = len(vocabulary["all_pair"]["id2str"])

    t_a = torch.empty(na, dim, dtype=torch.float32, device=D)
    t_o  = torch.empty(no, dim, dtype=torch.float32, device=D)
    t_c = torch.empty(np, dim, dtype=torch.float32, device=D)

    if rank == 0:
        t_a, t_o, t_c = encode_vocabulary_with_clip(clip, vocabulary, D=D)
        t_a = t_a.to(D)
        t_o = t_o.to(D)
        t_c = t_c.to(D)

    if world_size > 1 and dist.is_available() and dist.is_initialized():
        dist.broadcast(t_a, src=0)
        dist.broadcast(t_o, src=0)
        dist.broadcast(t_c, src=0)
        # 确保 NCCL broadcast 的异步写入完成，再允许后续代码读取 tensor。
        # 避免 Blackwell (RTX 5090) + P2P 下，NCCL 的 stream 与默认 CUDA stream
        # 之间缺少隐式同步导致后续读取死锁。
        torch.cuda.synchronize(D)
    return t_a, t_o, t_c
