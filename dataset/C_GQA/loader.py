import os
import random
import re

import torch
from PIL import Image
from torchvision.transforms import Resize, CenterCrop, Normalize, ToTensor
from torchvision.transforms import functional as TF

from dataset.base_dataset import DatasetLoader
from utils.misc import IMG_SIZE, BICUBIC, to_rgb

# CLIP ViT-B/32 normalization constants (must match misc.py transform_image)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD  = (0.26862954, 0.26130258, 0.27577711)


class CGQADataset(DatasetLoader):
    def __init__(self, root, split, ow=False):
        super().__init__(root, split, ow)
        self.gqa_bbox_lookup = None  # set externally for Scheme 3 Stage 1
        self.gqa_n_layers = 6        # set externally from len(cfg.layer_indices)

    def load_data_info(self):
        metas = torch.load(os.path.join(self.root, "annotation/metadata_compositional-split-natural.t7"))
        for meta in metas:
            a = re.sub(r"\.", " ", meta["attr"]).lower()
            o = re.sub(r"\.", " ", meta["obj" ]).lower()
            split = meta["set"]
            if split not in ["train", "test", "val"]: continue
            if (a, o) not in self.vocab["all_pair"]["set"]: continue

            img_name = meta["image"]
            img_path = os.path.join(self.img_path, img_name)

            self.data_info[split].append({
                "path": img_path,
                "image": None,
                "attr": a,
                "obj": o,
            })

    def __getitem__(self, idx):
        """Override to track augmentation params when bbox supervision is active.

        When ``gqa_bbox_lookup`` is set (Stage 1), the train split's geometry
        augmentations are applied manually so that flip / rotation parameters
        can be recorded.  Eval split always uses the standard transform.
        """
        data = self.data_info[self.split][idx]
        if data["image"] is None:
            img = Image.open(data["path"])

            if self.gqa_bbox_lookup is not None and self.split == "train":
                # --- Manual transform with aug tracking (Stage 1 train) ---
                resize = Resize(IMG_SIZE, interpolation=BICUBIC)
                crop = CenterCrop(IMG_SIZE)
                img = crop(resize(img))

                aug = {"flip": False, "rotate": 0.0}
                if random.random() < 0.5:
                    img = TF.hflip(img)
                    aug["flip"] = True
                angle = random.uniform(-5.0, 5.0)
                img = TF.rotate(img, angle, interpolation=BICUBIC, fill=0)
                aug["rotate"] = angle

                img = to_rgb(img)
                img = ToTensor()(img)
                img = Normalize(CLIP_MEAN, CLIP_STD)(img)

                return {
                    "path": data["path"],
                    "image": img,
                    "attr": data["attr"],
                    "obj": data["obj"],
                    "aug": aug,
                }
            else:
                img = self.transform(img)
                return {
                    "path": data["path"],
                    "image": img,
                    "attr": data["attr"],
                    "obj": data["obj"],
                }
        return data

    def collate_fn(self, datas):
        """Wrap parent collate_fn to inject bbox overlap fields for Stage 1.

        When ``gqa_bbox_lookup`` is active, CLIP-space bboxes are queried and
        then synchronised with the image augmentations recorded in ``__getitem__``
        before computing the overlap mask.
        """
        batch = super().collate_fn(datas)

        if self.gqa_bbox_lookup is not None:
            n_layers = self.gqa_n_layers
            bbox_overlap = []
            has_bbox = []
            aug_list = []
            for d in datas:
                obj_name = d["obj"]
                img_path = d["path"]

                # 1. Query bboxes in CLIP 224×224 space
                clip_bb = self.gqa_bbox_lookup.query_clip_bboxes(img_path, obj_name)

                # 2. Apply the same augmentations as the image
                aug = d.get("aug")
                if aug:
                    clip_bb = self.gqa_bbox_lookup.augment_clip_bboxes(
                        clip_bb, flip=aug.get("flip", False), angle=aug.get("rotate", 0.0),
                    )
                aug_list.append(aug or {})

                # 3. Compute overlap from augmented CLIP bboxes
                overlap = self.gqa_bbox_lookup.clip_bbox_to_overlap_mask(clip_bb)
                bbox_overlap.append(overlap.repeat(n_layers))
                has_bbox.append(len(clip_bb) > 0)

            batch["bbox_overlap"] = torch.stack(bbox_overlap)          # [B, n_layers*49]
            batch["has_bbox"]     = torch.tensor(has_bbox, dtype=torch.bool)
            batch["aug"]          = aug_list                            # for viz

        return batch
