import os
from typing import Union

import torch
from torch import nn
from transformers import CLIPProcessor, CLIPModel, BatchFeature

from utils import get_logger

from clip_modules.clip_model import load_clip
from clip_modules.tokenization_clip import SimpleTokenizer
from clip_modules.common import CustomTextEncoder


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
            torch.tensor: [B, dim], 未归一化的 cls_token
            torch.tensor: [B, N, dim], 最后一层隐藏层输出
        """
        with torch.no_grad():
            if isinstance(images, torch.Tensor):
                images = [images]
            if isinstance(images, list):
                images = self._process_data(images=images)
            
            feats = self.model.get_image_features(images["pixel_values"])
            cls_token = feats.pooler_output
            # cls_token = cls_token / cls_token.norm(p=2, dim=-1, keepdim=True)
            feat_map = feats.last_hidden_state
            feat_map = self.model.visual_projection(feat_map)
            return cls_token, feat_map

    def encode_text(self, text: Union[str, list[str], BatchFeature]):
        """CLIP 文本编码器

        Args:
            text (Union[str, list[str], BatchFeature])

        Returns:
            torch.tensor: [B, dim], 未归一化的 cls_token
            torch.tensor: [B, N, dim], 最后一层隐藏层输出
        """
        with torch.no_grad():
            if isinstance(text, str):
                text = [text]
            if isinstance(text, list):
                text = self._process_data(texts=text)
            
            feats = self.model.get_text_features(**text)
            cls_token = feats.pooler_output
            # cls_token = cls_token / cls_token.norm(p=2, dim=-1, keepdim=True)
            feat_map = feats.last_hidden_state
            return cls_token, feat_map


class CLIP2(nn.Module):
    def __init__(
        self, 
        clip_arch="ViT-B/32", 
        context_length=8, 
        adapter=False,
        attributes=None,
        classes=None,
        offset=None,
    ):
        super().__init__()
        self.adapter = adapter
        
        self.clip = load_clip(name=clip_arch, context_length=context_length)
        self.tokenizer = SimpleTokenizer()
        self.text_encoder = CustomTextEncoder(self.clip, self.tokenizer, self.clip.dtype)


        self.prompt_template = ["a photo of x x", "a photo of x", "a photo of x"]
        self.attributes = attributes
        self.classes = classes
        self.offset = offset

        self.token_ids, self.soft_att_obj, comp_ctx_vectors, attr_ctx_vectors, obj_ctx_vectors = self.construct_soft_prompt()
        
        self.soft_att_obj = nn.Parameter(self.soft_att_obj)
        self.comp_ctx_vectors = nn.Parameter(comp_ctx_vectors).cuda()
        self.attr_ctx_vectors = nn.Parameter(attr_ctx_vectors).cuda()
        self.obj_ctx_vectors = nn.Parameter(obj_ctx_vectors).cuda()

        for p in self.parameters():
            p.requires_grad = False


    def encode_image(self, x: torch.tensor):
        return self.encode_image_wo_adapter(x)
    
    def encode_image_wo_adapter(self, x: torch.tensor):
        x = self.clip.visual.conv1(x)  # shape = [*, width, grid, grid]
        x = x.reshape(x.shape[0], x.shape[1], -1)  # shape = [*, width, grid ** 2]
        x = x.permute(0, 2, 1)  # shape = [*, grid ** 2, width]
        x = torch.cat(
            [self.clip.visual.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device),
             x], dim=1)  # shape = [*, grid ** 2 + 1, width]
        x = x + self.clip.visual.positional_embedding.to(x.dtype)
        x = self.clip.visual.ln_pre(x)

        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.clip.visual.transformer(x)
        x = x.permute(1, 0, 2)  # LND -> NLD

        x = self.clip.visual.ln_post(x)

        if self.clip.visual.proj is not None:
            x = x @ self.clip.visual.proj
        return x[:, 0, :], x[:, 1:, :]

    def encode_text(self, token_ids, token_tensors=None):
        return self.text_encoder(token_ids, token_tensors, True)

    def construct_soft_prompt(self):
        # token_ids indicates the position of [EOS]
        token_ids = self.tokenizer(self.prompt_template, context_length=8).cuda()

        tokenized = torch.cat(
            [
                self.tokenizer(tok, context_length=8)
                for tok in self.attributes + self.classes
            ]
        )
        orig_token_embedding = self.clip.token_embedding(tokenized.cuda())
        soft_att_obj = torch.zeros(
            (len(self.attributes) + len(self.classes), orig_token_embedding.size(-1)),
        )
        for idx, rep in enumerate(orig_token_embedding):
            eos_idx = tokenized[idx].argmax()
            soft_att_obj[idx, :] = torch.mean(rep[1:eos_idx, :], axis=0)

        ctx_init = ["a photo of ", "a photo of ", "a photo of "]
        n_ctx = [len(ctx.split()) for ctx in ctx_init]
        prompt = self.tokenizer(ctx_init, context_length=8).cuda()
        with torch.no_grad():
            embedding = self.clip.token_embedding(prompt)

        comp_ctx_vectors = embedding[0, 1 : 1 + n_ctx[0], :].to(self.clip.dtype)
        attr_ctx_vectors = embedding[1, 1 : 1 + n_ctx[1], :].to(self.clip.dtype)
        obj_ctx_vectors = embedding[2, 1 : 1 + n_ctx[2], :].to(self.clip.dtype)
        
        return token_ids, soft_att_obj, comp_ctx_vectors, attr_ctx_vectors, obj_ctx_vectors

    def construct_token_tensors(self, pair_idx):
        attr_idx, obj_idx = pair_idx[:, 0], pair_idx[:, 1]
        token_tensor, num_elements = list(), [len(pair_idx), self.offset, len(self.classes)]
        for i_element in range(self.token_ids.shape[0]):
            class_token_ids = self.token_ids[i_element].repeat(num_elements[i_element], 1)
            token_tensor.append(self.clip.token_embedding(
                class_token_ids.cuda()
            ).type(self.clip.dtype))

        eos_idx = [int(self.token_ids[i_element].argmax()) for i_element in range(self.token_ids.shape[0])]
        soft_att_obj = self.soft_att_obj
        # comp
        token_tensor[0][:, eos_idx[0] - 2, :] = soft_att_obj[
            attr_idx
        ].type(self.clip.dtype)
        token_tensor[0][:, eos_idx[0] - 1, :] = soft_att_obj[
            obj_idx + self.offset
        ].type(self.clip.dtype)
        token_tensor[0][
            :, 1 : len(self.comp_ctx_vectors) + 1, :
        ] = self.comp_ctx_vectors.type(self.clip.dtype)
        # attr
        token_tensor[1][:, eos_idx[1] - 1, :] = soft_att_obj[
            :self.offset
        ].type(self.clip.dtype)
        token_tensor[1][
            :, 1 : len(self.attr_ctx_vectors) + 1, :
        ] = self.attr_ctx_vectors.type(self.clip.dtype)
        # obj
        token_tensor[2][:, eos_idx[2] - 1, :] = soft_att_obj[
            self.offset:
        ].type(self.clip.dtype)
        token_tensor[2][
            :, 1 : len(self.obj_ctx_vectors) + 1, :
        ] = self.obj_ctx_vectors.type(self.clip.dtype)

        return token_tensor
    
    def forward(self, batch, idx):
        batch_img = batch["image"].cuda()
        batch_cls, batch_patch = self.encode_image(batch_img.type(self.clip.dtype)) #(32 768), (32, 257, 768)
        # batch_cls_norm = batch_cls / batch_cls.norm(dim=-1, keepdim=True)

        token_tensors = self.construct_token_tensors(idx)
        
        t_a, _ = self.encode_text(self.token_ids[1], token_tensors[1])
        t_a_norm = t_a / t_a.norm(dim=-1, keepdim=True)

        t_o, _ = self.encode_text(self.token_ids[2], token_tensors[2])
        t_o_norm = t_o / t_o.norm(dim=-1, keepdim=True)

        t_c, _ = self.encode_text(self.token_ids[0], token_tensors[0])
        t_c_norm = t_c / t_c.norm(dim=-1, keepdim=True)

        # [B, 1, C], [K_a, C], [K_o, C], [K_c, C]
        return batch_cls, t_a_norm, t_o_norm, t_c_norm
