from torch.utils.data import DataLoader

from dataset.C_GQA.loader import CGQADataset
from dataset.MIT_States.loader import MITStatesDataset
from dataset.UT_Zappos.loader import UTZapposDataset
from dataset.sampler import Sampler
from model.clip import CLIP


if __name__ == "__main__":
    dataset1 = CGQADataset("/home/data/C-GQA", "train")
    dataset2 = MITStatesDataset("/home/data/MIT-States", "train")
    dataset3 = UTZapposDataset("/home/data/UT_Zappos50K", "train")

    sampler1 = Sampler(dataset1)
    sampler2 = Sampler(dataset2)
    sampler3 = Sampler(dataset3)

    print(len(sampler1))
    print(len(sampler2))
    print(len(sampler3))

    print(sampler1[0])
    print(sampler2[0])
    print(sampler3[0])

    dataloader1 = DataLoader(
        sampler1,
        batch_size=64,
        shuffle=True,
        num_workers=64,
        collate_fn=sampler1.collate_fn,
    )
    dataloader2 = DataLoader(
        sampler2,
        batch_size=64,
        shuffle=True,
        num_workers=64,
        collate_fn=sampler2.collate_fn,
    )
    dataloader3 = DataLoader(
        sampler3,
        batch_size=64,
        shuffle=True,
        num_workers=64,
        collate_fn=sampler3.collate_fn,
    )
    
    model = CLIP("/home/spfa/weights/clip_vit_base_patch32", "cuda:1")
    
    for batch in dataloader1:
        images = batch["image"]
        texts = batch["attr"]

        image_cls_token, image_feat_map, text_cls_token, text_feat_map = model.encode_pair(texts, images)
        print(image_cls_token.shape)
        print(image_feat_map.shape)
        print(text_cls_token.shape)
        print(text_feat_map.shape)
        break
