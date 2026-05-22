import os
import re

import torch

from dataset.base_dataset import BaseDataset, BaseEvalDataset



def MIT_states_loader(
    type: str, 
    root: str,
    split: str,
    ow: bool=False,
    tiny: bool=False,
):
    if type == "train":  base_class = BaseDataset
    elif type == "eval": base_class = BaseEvalDataset
    else:                raise TypeError

    class MITStatesDataset(BaseDataset):
        def __init__(self, root: str, split: str, ow: bool=False, tiny: bool=False):
            super().__init__(root, split, ow, tiny)

        def load_data_info(self):
            metadatas = torch.load(os.path.join(self.root, "annotation/metadata_compositional-split-natural.t7"))
            for metadata in metadatas:
                if (metadata["attr"], metadata["obj"]) not in self.vocabulary["pair"]["set"]: continue
                if metadata["set"] != self.split: continue
                img_name = metadata["image"]
                img_name = img_name.split("/")[-1]
                img_name = metadata["attr"] + " " + metadata["obj"] + "/" + img_name
                img_path = os.path.join(self.img_path, img_name)

                self.data_info.append({
                    "path": img_path,
                    "image": None,
                    "attr": re.sub(r"\.", " ", metadata["attr"]).lower(),
                    "obj": re.sub(r"\.", " ", metadata["obj"]).lower(),
                })
            if self.tiny:
                self.data_info = self.data_info[:100]
    return MITStatesDataset(root, split, ow, tiny)