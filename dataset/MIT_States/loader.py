import os
import re

import torch

from dataset.base_dataset import BaseDataset  # , BaseEvalDataset


class MITStatesDataset(BaseDataset):
    def __init__(self, root: str, split: str, ow: bool=False, tiny: bool=False):
        super().__init__(root, split, ow, tiny)
    
    def load_data_info(self):
        metas = torch.load(os.path.join(self.root, "annotation/metadata_compositional-split-natural.t7"))
        for meta in metas:
            a = re.sub(r"\.", " ", meta["attr"]).lower()
            o = re.sub(r"\.", " ", meta["obj" ]).lower()
            if (a, o) not in self.vocab["pair"]["set"]: continue
            if meta["set"] not in ["train", "test", "val"]: continue
            img_name = meta["image"]
            img_name = img_name.split("/")[-1]
            img_name = meta["attr"] + " " + meta["obj"] + "/" + img_name
            img_path = os.path.join(self.img_path, img_name)

            self.data_info[meta["set"]].append({
                "path": img_path,
                "image": None,
                "attr": a,
                "obj": o,
            })

    # def load_data_info(self):
    #     metadatas = torch.load(os.path.join(self.root, "annotation/metadata_compositional-split-natural.t7"))
    #     for metadata in metadatas:
    #         a = metadata["attr"]
    #         o = metadata["obj"]
    #         if (a, o) not in self.vocabulary["pair"]["set"]: continue
    #         if metadata["set"] != self.split: continue
    #         img_name = metadata["image"]
    #         img_name = img_name.split("/")[-1]
    #         img_name = metadata["attr"] + " " + metadata["obj"] + "/" + img_name
    #         img_path = os.path.join(self.img_path, img_name)

    #         self.data_info.append({
    #             "path": img_path,
    #             "image": None,
    #             "attr": re.sub(r"\.", " ", metadata["attr"]).lower(),
    #             "obj": re.sub(r"\.", " ", metadata["obj"]).lower(),
    #         })