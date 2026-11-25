import os
import re

import torch
from PIL import Image

from dataset.base_dataset import DatasetLoader


class CGQADataset(DatasetLoader):
    def __init__(self, root, split, ow=False):
        super().__init__(root, split, ow)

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
        data = self.data_info[self.split][idx]
        if data["image"] is None:
            img = Image.open(data["path"])
            img = self.transform(img)
            return {
                "path": data["path"],
                "image": img,
                "attr": data["attr"],
                "obj": data["obj"],
            }
        return data

    def collate_fn(self, datas):
        return super().collate_fn(datas)