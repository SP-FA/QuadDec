import os
import re

import torch

from dataset.base_dataset import BaseDataset  # , BaseEvalDataset


class UTZapposDataset(BaseDataset):
    def __init__(self, root: str, split: str, ow: bool=False, tiny: bool=False):
        super().__init__(root, split, ow, tiny)

    def load_data_info(self):
        metas = torch.load(os.path.join(self.root, "annotation/metadata_compositional-split-natural.t7"))
        for meta in metas:
            a = re.sub(r"\.", " ", meta["attr"]).lower()
            o = re.sub(r"\.", " ", meta["obj" ]).lower()
            if (a, o) not in self.vocab["pair"]["set"]: continue
            if meta["set"] not in ["train", "test", "val"]: continue
            img_name = meta["_image"]
            img_path = os.path.join(self.img_path, img_name)

            self.data_info.append({
                "path": img_path,
                "image": None,
                "attr": a,
                "obj": o,
            })