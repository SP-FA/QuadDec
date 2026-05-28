import os

from dataset.base_dataset import BaseDataset  # , BaseEvalDataset


class CGQADataset(BaseDataset):
    def __init__(self, root: str, split: str, ow: bool=False):
        super().__init__(root, split, ow)

    def load_data_info(self):
        imgs = os.listdir(self.img_path)
        for img in imgs:
            matched = False
            for split in ["train", "test", "val"]:
                for pair in self.vocab[f"{split}_pair"]["set"]:
                    a, o = pair
                    suffix = a + "-" + o
                    if suffix not in img: continue
                    self.data_info[split].append({
                        "path": os.path.join(self.img_path, img),
                        "image": None,
                        "attr": a,
                        "obj": o,
                    })
                    matched = True
                    break
                if matched: break

    # def load_data_info(self):
    #     img_lst = os.listdir(self.img_path)
    #     for img_name in img_lst:
    #         img_path = os.path.join(self.img_path, img_name)

    #         img_name = img_name[:-4].split("-")
    #         attr = re.sub(r"\.", " ", img_name[-2]).lower()
    #         obj = re.sub(r"\.", " ", img_name[-1]).lower()

    #         if attr not in self.vocabulary["attr"]["set"]: continue
    #         if  obj not in self.vocabulary["obj" ]["set"]: continue
    #         if (attr, obj) not in self.vocabulary["pair"]["set"]: continue
    #         self.data_info.append({
    #             "path": img_path,
    #             "image": None,
    #             "attr": attr,
    #             "obj": obj,
    #         })
    #     if self.tiny:
    #         self.data_info = self.data_info[:100]


# class CGQATrainDataset(CGQADataset, BaseDataset):
#     def __init__(self, root, split, ow=False, tiny=False):
#         super().__init__(root, split, ow, tiny)


# class CGQAEvalDataset(CGQADataset, BaseEvalDataset):
#     def __init__(self, root, split, ow=False, tiny=False):
#         super().__init__(root, split, ow, tiny)


# def C_GQA_loader(type: str, root, split, ow, tiny) -> BaseDataset:
#     if type == "train":  return CGQATrainDataset(root, split, ow, tiny)
#     elif type == "eval": return CGQAEvalDataset(root, split, ow, tiny)
#     else:                raise TypeError(f"Unsupported dataset type: {type}")
