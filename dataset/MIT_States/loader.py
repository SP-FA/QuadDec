import os
import re

import torch

from dataset.base_dataset import DatasetLoader


class MITStatesDataset(DatasetLoader):
    def __init__(self, root: str, split: str, ow: bool=False):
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
            img_name = img_name.split("/")[-1]
            img_name = meta["attr"] + " " + meta["obj"] + "/" + img_name
            img_path = os.path.join(self.img_path, img_name)

            self.data_info[split].append({
                "path": img_path,
                "image": None,
                "attr": a,
                "obj": o,
            })
