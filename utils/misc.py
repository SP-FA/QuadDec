import os
import yaml
import subprocess
from functools import lru_cache
from easydict import EasyDict

import torch
import torch.nn.functional as F
from torchvision.transforms import (
    CenterCrop, Compose, InterpolationMode,
    Normalize, RandomHorizontalFlip,
    RandomPerspective, RandomRotation, Resize,
    ToTensor
)


BICUBIC = InterpolationMode.BICUBIC
IMG_SIZE = 224



def to_rgb(image): return image.convert("RGB")


def transform_image(mode):
    if mode == "eval":
        return Compose([
            Resize(IMG_SIZE, interpolation=BICUBIC),
            CenterCrop(IMG_SIZE),
            to_rgb,
            ToTensor(),
            Normalize(
                (0.48145466, 0.4578275, 0.40821073),
                (0.26862954, 0.26130258, 0.27577711),
            ),
        ])
    return Compose([
        # RandomResizedCrop(IMG_SIZE, interpolation=BICUBIC),
        Resize(IMG_SIZE, interpolation=BICUBIC),
        CenterCrop(IMG_SIZE),
        RandomHorizontalFlip(),
        RandomPerspective(),
        RandomRotation(degrees=5),
        to_rgb,
        ToTensor(),
        Normalize(
            (0.48145466, 0.4578275, 0.40821073),
            (0.26862954, 0.26130258, 0.27577711),
        ),
    ])


def load_yaml(path):
    with open(path, 'r') as f:
        cfg = yaml.safe_load(f)
    return EasyDict(cfg)


def load_matching_state_dict(module, state_dict):
    """Load only the keys whose shapes match the current module.

    Checkpoints written before the dead-parameter cleanup still carry a few
    retired entries (e.g. ``LRPM.scale_a/gamma_a``); dropping them keeps old
    runs loadable without silently reshaping anything.

    Returns:
        (n_loaded, n_skipped)
    """
    own = module.state_dict()
    matched = {
        k: v for k, v in state_dict.items()
        if k in own and own[k].shape == v.shape
    }
    own.update(matched)
    module.load_state_dict(own)
    return len(matched), len(state_dict) - len(matched)


def worker_loader_kwargs(num_workers):
    """DataLoader options that are only legal when worker processes exist.

    PyTorch rejects ``persistent_workers`` / ``prefetch_factor`` when
    ``num_workers == 0`` (e.g. a single-GPU debug run), so only pass them then.
    """
    num_workers = max(0, int(num_workers))
    kwargs = {"num_workers": num_workers}
    if num_workers > 0:
        kwargs.update(
            persistent_workers=True,
            prefetch_factor=4,
            multiprocessing_context="spawn",
        )
    return kwargs


def vocab_logits(
    z: torch.Tensor,
    vocab_emb: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """
    Args:
        z: [B, C]
        vocab_emb: [K, C] (CLIP text cls, L2-normalized)
        temperature
    """
    z = F.normalize(z.float(), dim=-1, eps=1e-8)
    return (z @ vocab_emb.float().t()) / float(temperature)


@lru_cache(maxsize=1)
def get_git_branch() -> str:
    """返回当前 git 分支名，若不可用则返回 'unknown'。结果会被缓存。"""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode == 0:
            branch = result.stdout.strip()
            if branch and branch != "HEAD":
                return branch
        return "unknown"
    except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
        return "unknown"


def get_viz_path(output_dir: str, viz_name: str) -> str:
    """返回可视化保存目录：output_dir / <git_branch> / viz_name"""
    return os.path.join(output_dir, get_git_branch(), viz_name)
