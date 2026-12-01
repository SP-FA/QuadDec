import os
import re
from itertools import product
from PIL import Image

import torch
from torch.utils.data import Dataset

from utils.misc import transform_image


class BaseDataset(Dataset):
    """Base dataset class for CZSL
    Attributes:
        root (str): The root directory of the dataset
        split (str): The split of the dataset, one of "train", "val", "test"
        ow (bool): Whether to use open-world setting
    """
    def __init__(self, root: str, split: str, ow: bool):
        self.root = root
        self.split = split
        self.ow = ow
        self.img_path = os.path.join(root, f"images")

        self.vocab = {
            "attr": {"set": set(), "str2id": {}, "id2str": []},
            "obj" : {"set": set(), "str2id": {}, "id2str": []},
            "all_pair": {"set": set(), "str2id": {}, "id2str": []},
            "train_pair": {"set": set(), "str2id": {}, "id2str": []},
            "eval_pair": {"set": set(), "str2id": {}, "id2str": []},
            "test_pair": {"set": set()},
            "val_pair": {"set": set()},
        }
        self.load_vocabulary()
        
        self.data_info = {
            "train": [],
            "test": [],
            "val": [],
        }
        self.load_data_info()

        self.vocab_embed = {
            "train": [],
            "all": [],
        }
    
    def load_data_info(self):
        """self.data_info is a list of dict

        self.data_info = [{
            "image": torch.tensor,
            "attr": str,
            "obj": str,
        }]
        """
        raise NotImplementedError
    
    def load_vocabulary(self):
        """
        self.vocab = {
            "pair": {"set": set(), "str2id": {}, "id2str": []},  # 所有的 pair，闭世界是 train + test + val，开世界是笛卡尔积
            "attr": {"set": set(), "str2id": {}, "id2str": []},  # 所有 attr，train + test + val
            "obj": {"set": set(), "str2id": {}, "id2str": []},
            "train_pair": {"set": set(), "str2id": {}, "id2str": []},  # 训练集
            "eval_pair": {"set": set(), "str2id": {}, "id2str": []},  # 测试集，闭世界是 train + test / val，开世界 = pair
            "all_id_pair": torch.tensor,  # pair 中按 id 顺序的每一个 pair 对应的 attr 和 obj id
            "train_id_pair": torch.tensor,
        }
        """
        raise NotImplementedError

    def set_vocab_embeddings(self, t_a, t_o, t_c):
        raise NotImplementedError

    def __len__(self):
        raise NotImplementedError
    
    def __getitem__(self, idx):
        raise NotImplementedError

    def collate_fn(self, datas):
        raise NotImplementedError


class DatasetLoader(BaseDataset):
    def __init__(self, root, split, ow=False):
        super().__init__(root, split, ow)
    
    def load_vocabulary(self):
        for split in ["train", "test", "val"]:
            path = os.path.join(self.root, f"annotation/{split}_pairs.txt")
            with open(path, "r") as f:
                lines = f.read().strip().split('\n')
                a = [re.sub(r"\.", " ", l.split()[0]).lower() for l in lines]
                o = [re.sub(r"\.", " ", l.split()[1]).lower() for l in lines]
                pairs = [(a[i], o[i]) for i in range(len(a))]
            self.vocab["attr"]["set"].update(a)
            self.vocab["obj"]["set"].update(o)
            self.vocab[f"{split}_pair"]["set"].update(pairs)

        if self.ow:
            attr = self.vocab["attr"]["set"]
            obj = self.vocab["obj"]["set"]
            self.vocab["all_pair"]["set"] = set(product(attr, obj))
            self.vocab["eval_pair"]["set"] = self.vocab["all_pair"]["set"]
        else:
            self.vocab["all_pair"]["set"] = (
                self.vocab["train_pair"]["set"] |
                self.vocab["test_pair"]["set"] |
                self.vocab["val_pair"]["set"]
            )
            self.vocab["eval_pair"]["set"] = (
                self.vocab["train_pair"]["set"] | 
                self.vocab[f"{self.split}_pair"]["set"]
            )
        
        for key in ["attr", "obj", "all_pair", "train_pair"]:
            sorted_items = sorted(self.vocab[key]["set"])
            self.vocab[key]["str2id"] = {item: idx for idx, item in enumerate(sorted_items)}
            self.vocab[key]["id2str"] = sorted_items

        # 代码实际只用 all_id_pair（评估）和 train_id_pair（训练）；
        # eval_pair 只以 set 形式供 close_mask 使用，不生成行序索引。
        for name in ["all", "train"]:
            id_pair = torch.tensor([
                (self.vocab["attr"]["str2id"][a], self.vocab["obj"]["str2id"][o]) 
                for a, o in self.vocab[f"{name}_pair"]["id2str"]
            ])
            self.vocab[f"{name}_id_pair"] = id_pair


class DatasetSampler(BaseDataset):
    def __init__(self, root, split, ow):
        super().__init__(root, split, ow)
    
    def __len__(self):
        return len(self.data_info[self.split])
    
    def __getitem__(self, idx):
        data = self.data_info[self.split][idx]

        if data["image"] is None:
            img = Image.open(data["path"])
            img = self.transform(img)
            # self.data_info[self.split][idx]["image"] = img
            return {
                "path": data["path"],
                "image": img,
                "attr": data["attr"],
                "obj": data["obj"],
            }
        return data


class BaseTrainDataset(DatasetSampler):
    def __init__(self, root, split, ow):
        super().__init__(root, split, ow)
        self.transform = transform_image("train")
    
    @property
    def label(self):
        """Return integer labels for the full training set as numpy arrays."""
        import numpy as np
        data = self.data_info[self.split]
        obj_label = np.array(
            [self.vocab["obj"]["str2id"][d["obj"]] for d in data],
            dtype=np.int64,
        )
        attr_label = np.array(
            [self.vocab["attr"]["str2id"][d["attr"]] for d in data],
            dtype=np.int64,
        )
        pair_label = np.array(
            [self.vocab["train_pair"]["str2id"][(d["attr"], d["obj"])] for d in data],
            dtype=np.int64,
        )
        return {"obj_label": obj_label, "attr_label": attr_label, "pair_label": pair_label}

    def set_vocab_embeddings(self, t_a, t_o, t_c):
        pairs = sorted(self.vocab["train_pair"]["set"])
        new_t_c = []
        for pair in pairs:
            pair_id = self.vocab["all_pair"]["str2id"][pair]
            new_t_c.append(t_c[pair_id])
        self.vocab_embed["train"] = [t_a, t_o, torch.stack(new_t_c)]
    
    def collate_fn(self, datas):
        obj_label = torch.tensor(
            [self.vocab["obj"]["str2id"][d["obj"]] for d in datas],
            dtype=torch.long,
        )
        attr_label = torch.tensor(
            [self.vocab["attr"]["str2id"][d["attr"]] for d in datas],
            dtype=torch.long,
        )
        pair_label = torch.tensor(
            [self.vocab["train_pair"]["str2id"][(d["attr"], d["obj"])] for d in datas],
            dtype=torch.long,
        )
        return {
            "image": torch.stack([data["image"] for data in datas]),
            "obj_label": obj_label,
            "attr_label": attr_label,
            "pair_label": pair_label,
            "image_paths": [data["path"] for data in datas],
        }


class BaseEvalDataset(DatasetSampler):
    def __init__(self, root, split, ow):
        super().__init__(root, split, ow)
        self.transform = transform_image("eval")
                
        pairs = sorted(self.vocab["all_pair"]["set"])
        if self.ow:
            self.close_mask = torch.tensor(
                [1 for _ in pairs],
                dtype=torch.bool
            )
        else:
            self.close_mask = torch.tensor(
                [1 if p in self.vocab["eval_pair"]["set"] else 0 for p in pairs],
                dtype=torch.bool
            )
        self.seen_mask = torch.tensor(
            [1 if p in self.vocab["train_pair"]["set"] else 0 for p in pairs],
            dtype=torch.bool
        )

    def set_vocab_embeddings(self, t_a, t_o, t_c):
        """评估词表：t_c 按 all_pair 行序存放（与 eval collate 的 pair_label、
        SetEvaluator 的 all_id_pair 一致）。

        Args:
            t_a: [K_a, C]
            t_o: [K_o, C]
            t_c: [K_c, C]
        """
        self.vocab_embed["all"] = [t_a, t_o, t_c]
    
    def collate_fn(self, datas):
        obj_label = torch.tensor(
            [self.vocab["obj"]["str2id"][d["obj"]] for d in datas],
            dtype=torch.long,
        )
        attr_label = torch.tensor(
            [self.vocab["attr"]["str2id"][d["attr"]] for d in datas],
            dtype=torch.long,
        )
        pair_label = torch.tensor(
            [self.vocab["all_pair"]["str2id"][(d["attr"], d["obj"])] for d in datas],
            dtype=torch.long,
        )
        return {
            "image": torch.stack([data["image"] for data in datas]),
            "obj_label": obj_label,
            "attr_label": attr_label,
            "pair_label": pair_label,
            "image_paths": [data["path"] for data in datas],
        }
