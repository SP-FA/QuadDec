from PIL import Image

import torch
from torch.utils.data import Dataset

from dataset.base_dataset import BaseDataset
from utils.misc import transform_image


class Sampler(Dataset):
    def __init__(self, dataset: BaseDataset):
        self.dataset = dataset
        self.transform = transform_image(dataset.split)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        data = self.dataset.data_info[idx]
        if data["image"] is None:
            img = Image.open(data["path"])
            img = self.transform(img)
            # self.dataset.data_info[idx]["image"] = img
            return {
                "path": data["path"],
                "image": img,
                "attr": data["attr"],
                "obj": data["obj"],
            }
        return self.dataset.data_info[idx]
    
    def collate_fn(self, datas):
        voc = self.dataset.vocabulary
        obj_label = torch.tensor(
            [voc["obj"]["str2id"][d["obj"]] for d in datas],
            dtype=torch.long,
        )
        attr_label = torch.tensor(
            [voc["attr"]["str2id"][d["attr"]] for d in datas],
            dtype=torch.long,
        )
        pair_label = torch.tensor(
            [voc["pair"]["str2id"][(d["attr"], d["obj"])] for d in datas],
            dtype=torch.long,
        )
        return {
            "image": torch.stack([data["image"] for data in datas]),
            "comp": ["a photo of " + datas[i]["attr"] + " " + datas[i]["obj"] for i in range(len(datas))],
            "attr": ["a photo of " + d["attr"] for d in datas],
            "obj" : ["a photo of " + d["obj" ] for d in datas],
            "obj_label": obj_label,
            "attr_label": attr_label,
            "pair_label": pair_label,
        }
    