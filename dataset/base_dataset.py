import os
import random
from itertools import product

import torch


class BaseDataset:
    def __init__(self, root: str, split: str, ow: bool, tiny: bool):
        """Base dataset class for CZSL
        Args:
            root (str): The root directory of the dataset
            split (str): The split of the dataset, one of "train", "val", "test"
            ow (bool): Whether to use open-world setting
            tiny (bool): Whether to use a small subset of the dataset for debugging
        """
        self.root = root
        self.split = split
        self.ow = ow
        self.tiny = tiny
        self.anno_path = os.path.join(root, f"annotation/{split}_pairs.txt")
        self.img_path = os.path.join(root, f"images")

        self.vocabulary = {
            "pair": {"set": set(), "str2id": {}, "id2str": []},
            "attr": {"set": set(), "str2id": {}, "id2str": []},
            "obj": {"set": set(), "str2id": {}, "id2str": []},
        }
        self.load_vocabulary()
        
        self.data_info = []
        self.load_data_info()

    def __len__(self):
        return len(self.data_info)
    
    def load_vocabulary(self):
        """self.vocabulary is a dict of list

        self.vocabulary = {
            "pair": {"set": set(), "str2id": {}, "id2str": []},
            "attr": {"set": set(), "str2id": {}, "id2str": []},
            "obj": {"set": set(), "str2id": {}, "id2str": []},
            "id_pair": torch.tensor,
        }
        """
        train_path = os.path.join(self.root, f"annotation/train_pairs.txt")
        test_path = os.path.join(self.root, f"annotation/test_pairs.txt")
        val_path = os.path.join(self.root, f"annotation/val_pairs.txt")
        split_path = os.path.join(self.root, f"annotation/{self.split}_pairs.txt")

        for path in [train_path, test_path, val_path]:
            with open(path, "r") as f:
                pairs = f.read().strip().split('\n')
                pairs = [l.split() for l in pairs]
                pairs = list(map(tuple, pairs))
            attrs, objs = zip(*pairs)
            self.vocabulary["attr"]["set"].update(attrs)
            self.vocabulary["obj"]["set"].update(objs)
            if path == split_path:
                self.vocabulary["pair"]["set"].update(pairs)

        if self.ow:
            attr = self.vocabulary["attr"]["set"]
            obj = self.vocabulary["obj"]["set"]
            self.vocabulary["pair"]["set"] = set(product(attr, obj))
        
        for key in ["attr", "obj", "pair"]:
            sorted_items = sorted(self.vocabulary[key]["set"])
            self.vocabulary[key]["str2id"] = {item: idx for idx, item in enumerate(sorted_items)}
            self.vocabulary[key]["id2str"] = sorted_items

        id_pair = torch.tensor([
            (self.vocabulary["attr"]["str2id"][a], self.vocabulary["obj"]["str2id"][o]) 
            for a, o in self.vocabulary["pair"]["id2str"]
        ])
        self.vocabulary["id_pair"] = id_pair


    def select_image(self, data_id: int) -> str:
        """Select an image for the given data_id
        
        Returns:
            str: The file name of the selected image
        """
        attr = self.annotations[data_id]["attr"]
        obj  = self.annotations[data_id]["obj"]
        key = f"{attr}-{obj}"

        selected_img = self.imgs[key]
        return random.choice(selected_img)

    def load_data_info(self):
        """self.data_info is a list of dict

        self.data_info = [{
            "image": torch.tensor,
            "attr": str,
            "obj": str,
        }]
        """
        raise NotImplementedError


class BaseEvalDataset(BaseDataset):
    def __init__(self, root: str, split: str, ow: bool, tiny: bool):
        super().__init__(root, split, ow, tiny)

    def load_vocabulary(self):
        for split in ["train", "test", "val"]:
            self.vocabulary[f"{split}_pair"] = {"set": set()}
            path = os.path.join(self.root, f"annotation/{split}_pairs.txt")
            with open(path, "r") as f:
                pairs = f.read().strip().split('\n')
                pairs = [l.split() for l in pairs]
                pairs = list(map(tuple, pairs))
            attrs, objs = zip(*pairs)
            self.vocabulary["attr"]["set"].update(attrs)
            self.vocabulary["obj"]["set"].update(objs)
            self.vocabulary[f"{split}_pair"]["set"].update(pairs)

        if self.ow:
            attr = self.vocabulary["attr"]["set"]
            obj = self.vocabulary["obj"]["set"]
            self.vocabulary["pair"]["set"] = set(product(attr, obj))
        else:
            self.vocabulary["pair"]["set"] = (
                self.vocabulary["train_pair"]["set"] |
                self.vocabulary["test_pair"]["set"] |
                self.vocabulary["val_pair"]["set"]
            )
        
        for key in ["attr", "obj", "pair"]:
            sorted_items = sorted(self.vocabulary[key]["set"])
            self.vocabulary[key]["str2id"] = {item: idx for idx, item in enumerate(sorted_items)}
            self.vocabulary[key]["id2str"] = sorted_items

        id_pair = torch.tensor([
            (self.vocabulary["attr"]["str2id"][a], self.vocabulary["obj"]["str2id"][o]) 
            for a, o in self.vocabulary["pair"]["id2str"]
        ])
        self.vocabulary["id_pair"] = id_pair

        seen_id_pair = torch.tensor([
            (self.vocabulary["attr"]["str2id"][a], self.vocabulary["obj"]["str2id"][o]) 
            for a, o in self.vocabulary["train_pair"]["set"]
        ])
        self.vocabulary["seen_id_pair"] = seen_id_pair
