import os
import re
import random
from itertools import product
from PIL import Image

import torch
from torch.utils.data import Dataset

from utils.misc import transform_image


class BaseDataset(Dataset):
    def __init__(self, root: str, split: str, ow: bool):
        """Base dataset class for CZSL
        Args:
            root (str): The root directory of the dataset
            split (str): The split of the dataset, one of "train", "val", "test"
            ow (bool): Whether to use open-world setting
        """
        self.root = root
        self.split = split
        self.ow = ow
        self.anno_path = os.path.join(root, f"annotation/{split}_pairs.txt")
        self.img_path = os.path.join(root, f"images")
        self.transform = {
            "train": transform_image("train"),
            "eval": transform_image(self.split)
        }

        self.vocab = {
            "pair": {"set": set(), "str2id": {}, "id2str": []},
            "attr": {"set": set(), "str2id": {}, "id2str": []},
            "obj" : {"set": set(), "str2id": {}, "id2str": []},
            "train_pair": {"set": set(), "str2id": {}, "id2str": []},
            "eval_pair": {"set": set(), "str2id": {}, "id2str": []},
        }
        self.load_vocabulary()
        
        self.mode = "train"  # "train" / "eval"
        self.data_info = {
            "train": [],
            "test": [],
            "val": [],
        }
        self.load_data_info()

        self.vocab_embed = {
            "train": [],
            "eval": [],
            "all": [],
        }
    
    def __len__(self):
        if self.mode == "train": return len(self.data_info["train"   ])
        else:                    return len(self.data_info[self.split])
    
    def __getitem__(self, idx):
        if self.mode == "train": data = self.data_info["train"   ][idx]
        else:                    data = self.data_info[self.split][idx]

        if data["image"] is None:
            img = Image.open(data["path"])
            img = self.transform[self.mode](img)
            # if self.mode == "train": self.data_info["train"   ][idx]["image"] = img
            # else:                    self.data_info[self.split][idx]["image"] = img
            return {
                "path": data["path"],
                "image": img,
                "attr": data["attr"],
                "obj": data["obj"],
            }
        return data
    
    def train(self): self.mode = "train"
    def eval (self): self.mode = "eval"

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
            "eval_id_pair": torch.tensor,
        }
        """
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
            self.vocab["pair"]["set"] = set(product(attr, obj))
            self.vocab["eval_pair"]["set"] = self.vocab["pair"]["set"]
        else:
            self.vocab["pair"]["set"] = (
                self.vocab["train_pair"]["set"] |
                self.vocab["test_pair"]["set"] |
                self.vocab["val_pair"]["set"]
            )
            self.vocab["eval_pair"]["set"] = (
                self.vocab["train_pair"]["set"] | 
                self.vocab[f"{self.split}_pair"]["set"]
            )
        
        for key in ["attr", "obj", "pair", "train_pair", "eval_pair"]:
            sorted_items = sorted(self.vocab[key]["set"])
            self.vocab[key]["str2id"] = {item: idx for idx, item in enumerate(sorted_items)}
            self.vocab[key]["id2str"] = sorted_items

        for name in ["all", "train", "eval"]:
            id_pair = torch.tensor([
                (self.vocab["attr"]["str2id"][a], self.vocab["obj"]["str2id"][o]) 
                for a, o in self.vocab[f"{name}_pair"]["id2str"]
            ])
            self.vocab[f"{name}_id_pair"] = id_pair

    def load_data_info(self):
        """self.data_info is a list of dict

        self.data_info = [{
            "image": torch.tensor,
            "attr": str,
            "obj": str,
        }]
        """
        raise NotImplementedError
    
    def set_vocab_embedding(self, t_a, t_o, t_c):
        """将属性、对象、组合的 word embedding 按照训练集、测试集的方式划分
        其中，训练集的 embedding 仅包含训练集，
        而测试集的 embedding 根据闭世界、开世界测试方式不同：
            1. 闭世界测试下的 embedding 包含训练集和 test / val 集（seen + unseen）
            2. 开世界测试下的 embedding 是全集

        Args:
            t_a: [K_a, C]
            t_o: [K_o, C]
            t_c: [K_c, C]
        """
        self.vocab_embed["all"] = [t_a, t_o, t_c]
        train_pair = sorted(self.vocab["train_pair"]["set"])
        eval_pair = sorted(self.vocab["eval_pair"]["set"])

        for pairs, mode in [(train_pair, "train"), (eval_pair, "eval")]:
            new_t_c = []
            for pair in pairs:
                pair_id = self.vocab["pair"]["str2id"][pair]
                new_t_c.append(t_c[pair_id])
            self.vocab_embed[mode] = [t_a, t_o, torch.stack(new_t_c)]

        eval_pairs = sorted(self.vocab["eval_pair"]["set"])
        self.seen_mask = torch.tensor(
            [1 if p in self.vocab["train_pair"]["set"] else 0 for p in eval_pairs],
            dtype=torch.bool
        )
    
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
            [self.vocab[f"{self.mode}_pair"]["str2id"][(d["attr"], d["obj"])] for d in datas],
            dtype=torch.long,
        )
        return {
            "image": torch.stack([data["image"] for data in datas]),
            "obj_label": obj_label,
            "attr_label": attr_label,
            "pair_label": pair_label,
        }


# class BaseDataset:
#     def __init__(self, root: str, split: str, ow: bool, tiny: bool):
#         """Base dataset class for CZSL
#         Args:
#             root (str): The root directory of the dataset
#             split (str): The split of the dataset, one of "train", "val", "test"
#             ow (bool): Whether to use open-world setting
#             tiny (bool): Whether to use a small subset of the dataset for debugging
#         """
#         self.root = root
#         self.split = split
#         self.ow = ow
#         self.tiny = tiny
#         self.anno_path = os.path.join(root, f"annotation/{split}_pairs.txt")
#         self.img_path = os.path.join(root, f"images")

#         self.vocabulary = {
#             "pair": {"set": set(), "str2id": {}, "id2str": []},
#             "attr": {"set": set(), "str2id": {}, "id2str": []},
#             "obj" : {"set": set(), "str2id": {}, "id2str": []},
#         }
#         self.load_vocabulary()
        
#         self.data_info = []
#         self.load_data_info()

#     def __len__(self):
#         return len(self.data_info)
    
#     def load_vocabulary(self):
#         """self.vocabulary is a dict of list

#         self.vocabulary = {
#             "pair": {"set": set(), "str2id": {}, "id2str": []},
#             "attr": {"set": set(), "str2id": {}, "id2str": []},
#             "obj": {"set": set(), "str2id": {}, "id2str": []},
#             "id_pair": torch.tensor,
#         }
#         """
#         train_path = os.path.join(self.root, f"annotation/train_pairs.txt")
#         test_path = os.path.join(self.root, f"annotation/test_pairs.txt")
#         val_path = os.path.join(self.root, f"annotation/val_pairs.txt")
#         split_path = os.path.join(self.root, f"annotation/{self.split}_pairs.txt")

#         for path in [train_path, test_path, val_path]:
#             with open(path, "r") as f:
#                 pairs = f.read().strip().split('\n')
#                 pairs = [l.split() for l in pairs]
#                 pairs = list(map(tuple, pairs))
#             attrs, objs = zip(*pairs)
#             self.vocabulary["attr"]["set"].update(attrs)
#             self.vocabulary["obj"]["set"].update(objs)
#             if path == split_path:
#                 self.vocabulary["pair"]["set"].update(pairs)

#         if self.ow:
#             attr = self.vocabulary["attr"]["set"]
#             obj = self.vocabulary["obj"]["set"]
#             self.vocabulary["pair"]["set"] = set(product(attr, obj))
        
#         for key in ["attr", "obj", "pair"]:
#             sorted_items = sorted(self.vocabulary[key]["set"])
#             self.vocabulary[key]["str2id"] = {item: idx for idx, item in enumerate(sorted_items)}
#             self.vocabulary[key]["id2str"] = sorted_items

#         id_pair = torch.tensor([
#             (self.vocabulary["attr"]["str2id"][a], self.vocabulary["obj"]["str2id"][o]) 
#             for a, o in self.vocabulary["pair"]["id2str"]
#         ])
#         self.vocabulary["id_pair"] = id_pair


#     def select_image(self, data_id: int) -> str:
#         """Select an image for the given data_id
        
#         Returns:
#             str: The file name of the selected image
#         """
#         attr = self.annotations[data_id]["attr"]
#         obj  = self.annotations[data_id]["obj"]
#         key = f"{attr}-{obj}"

#         selected_img = self.imgs[key]
#         return random.choice(selected_img)

#     def load_data_info(self):
#         """self.data_info is a list of dict

#         self.data_info = [{
#             "image": torch.tensor,
#             "attr": str,
#             "obj": str,
#         }]
#         """
#         raise NotImplementedError


# class BaseEvalDataset(BaseDataset):
#     def __init__(self, root: str, split: str, ow: bool, tiny: bool):
#         super().__init__(root, split, ow, tiny)

#     def load_vocabulary(self):
#         for split in ["train", "test", "val"]:
#             self.vocabulary[f"{split}_pair"] = {"set": set()}
#             path = os.path.join(self.root, f"annotation/{split}_pairs.txt")
#             with open(path, "r") as f:
#                 pairs = f.read().strip().split('\n')
#                 pairs = [l.split() for l in pairs]
#                 pairs = list(map(tuple, pairs))
#             attrs, objs = zip(*pairs)
#             self.vocabulary["attr"]["set"].update(attrs)
#             self.vocabulary["obj"]["set"].update(objs)
#             self.vocabulary[f"{split}_pair"]["set"].update(pairs)

#         if self.ow:
#             attr = self.vocabulary["attr"]["set"]
#             obj = self.vocabulary["obj"]["set"]
#             self.vocabulary["pair"]["set"] = set(product(attr, obj))
#         else:
#             self.vocabulary["pair"]["set"] = (
#                 self.vocabulary["train_pair"]["set"] |
#                 self.vocabulary["test_pair"]["set"] |
#                 self.vocabulary["val_pair"]["set"]
#             )
        
#         for key in ["attr", "obj", "pair"]:
#             sorted_items = sorted(self.vocabulary[key]["set"])
#             self.vocabulary[key]["str2id"] = {item: idx for idx, item in enumerate(sorted_items)}
#             self.vocabulary[key]["id2str"] = sorted_items

#         id_pair = torch.tensor([
#             (self.vocabulary["attr"]["str2id"][a], self.vocabulary["obj"]["str2id"][o]) 
#             for a, o in self.vocabulary["pair"]["id2str"]
#         ])
#         self.vocabulary["id_pair"] = id_pair

#         seen_id_pair = torch.tensor([
#             (self.vocabulary["attr"]["str2id"][a], self.vocabulary["obj"]["str2id"][o]) 
#             for a, o in self.vocabulary["train_pair"]["set"]
#         ])
#         self.vocabulary["seen_id_pair"] = seen_id_pair
