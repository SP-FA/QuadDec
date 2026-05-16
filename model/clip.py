import os
from typing import Union

import torch
from torch import nn
from transformers import CLIPProcessor, CLIPModel, BatchFeature

from utils import get_logger


class CLIP(nn.Module):
    def __init__(self, path: str):
        super().__init__()
        if not os.path.exists(path):
            raise FileNotFoundError(f"模型目录不存在: {path}")

        if not os.path.exists(os.path.join(path, "config.json")):
            raise FileNotFoundError(f"缺少 config.json，请确认模型已完整下载")
        
        self.model = CLIPModel.from_pretrained(path, local_files_only=True)
        self.processor = CLIPProcessor.from_pretrained(path, local_files_only=True)

        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False
    
    def train(self, mode: bool=True):
        """
        覆盖父类的 train 方法。防止模型的 dropout 和 batchnorm 层在训练时行为不一致
        """
        self.model.eval()
        return self
    
    def _process_data(self, texts: list[str]=None, images: list[torch.tensor]=None):
        return self.processor(
            text=texts,
            images=images,
            return_tensors="pt",
            padding=True,
        ).to(self.model.device)
    
    def encode_pair(self, texts: Union[str, list[str]], images: Union[torch.tensor, list[torch.tensor]]):
        """CLIP 编码器

        Args:
            texts (Union[str, list[str]])
            images (Union[torch.tensor, list[torch.tensor]])

        Returns:
            torch.tensor: [B, dim], 图像分支归一化后的 cls_token
            torch.tensor: [B, N, dim], 图像分支最后一层隐藏层输出
            torch.tensor: [B, dim], 文本分支归一化后的 cls_token
            torch.tensor: [B, N, dim], 文本分支最后一层隐藏层输出
        """
        with torch.no_grad():
            if isinstance(texts, str):
                texts = [texts]
            if isinstance(images, torch.Tensor):
                images = [images]
            
            data = self._process_data(texts=texts, images=images)
            image_cls_token, image_feat_map = self.encode_image(data)
            text_cls_token, text_feat_map = self.encode_text(data)
            return image_cls_token, image_feat_map, text_cls_token, text_feat_map
    
    def encode_image(self, images: Union[torch.tensor, list[torch.tensor], BatchFeature]):
        """CLIP 图像编码器

        Args:
            images (Union[torch.tensor, list[torch.tensor], BatchFeature])

        Returns:
            torch.tensor: [B, dim], 归一化后的 cls_token
            torch.tensor: [B, N, dim], 最后一层隐藏层输出
        """
        with torch.no_grad():
            if isinstance(images, torch.Tensor):
                images = [images]
            if isinstance(images, list):
                images = self._process_data(images=images)
            
            feats = self.model.get_image_features(images["pixel_values"])
            cls_token = feats.pooler_output
            cls_token = cls_token / cls_token.norm(p=2, dim=-1, keepdim=True)
            feat_map = feats.last_hidden_state
            feat_map = self.model.visual_projection(feat_map)
            return cls_token, feat_map

    def encode_text(self, text: Union[str, list[str], BatchFeature]):
        """CLIP 文本编码器

        Args:
            text (Union[str, list[str], BatchFeature])

        Returns:
            torch.tensor: [B, dim], 归一化后的 cls_token
            torch.tensor: [B, N, dim], 最后一层隐藏层输出
        """
        with torch.no_grad():
            if isinstance(text, str):
                text = [text]
            if isinstance(text, list):
                text = self._process_data(texts=text)
            
            feats = self.model.get_text_features(**text)
            cls_token = feats.pooler_output
            cls_token = cls_token / cls_token.norm(p=2, dim=-1, keepdim=True)
            feat_map = feats.last_hidden_state
            return cls_token, feat_map
