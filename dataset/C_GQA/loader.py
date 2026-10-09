import os
import re

import torch

from dataset.base_dataset import DatasetLoader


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

    def collate_fn(self, datas):
        """Wrap parent collate_fn to inject bbox overlap fields for Stage 1."""
        batch = super().collate_fn(datas)

        if self.gqa_bbox_lookup is not None:
            n_layers = self.gqa_n_layers
            bbox_overlap = []
            has_bbox = []
            for d in datas:
                obj_name = d["obj"]
                img_path = d["path"]
                overlap = self.gqa_bbox_lookup.get_overlap_tensor(
                    img_path, obj_name, n_layers=n_layers,
                )  # [294]
                bbox_overlap.append(overlap)
                has_bbox.append(self.gqa_bbox_lookup.has_match(img_path, obj_name))

            batch["bbox_overlap"] = torch.stack(bbox_overlap)        # [B, 294]
            batch["has_bbox"] = torch.tensor(has_bbox, dtype=torch.bool)  # [B]

        return batch
