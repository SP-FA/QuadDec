import yaml
import copy
from easydict import EasyDict

import torch
from torch import nn
import torch.nn.functional as F
from torchvision.transforms import (
    CenterCrop, Compose, InterpolationMode,
    Normalize, RandomHorizontalFlip,
    RandomPerspective, RandomRotation, Resize,
    ToTensor
)
from torchvision.transforms.transforms import RandomResizedCrop


BICUBIC = InterpolationMode.BICUBIC
IMG_SIZE = 224



def to_rgb(image): return image.convert("RGB")


def transform_image(split):
    if split == "test" or split == "val":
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
        try:
            cfg = yaml.load(f, Loader=yaml.FullLoader)
        except Exception:
            cfg = yaml.load(f)
    return EasyDict(cfg)


def clone_layers(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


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
    return (z @ vocab_emb.t()) / float(temperature)
