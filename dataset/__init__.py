import sys

from dataset.C_GQA.loader import CGQADataset
from dataset.MIT_States.loader import MITStatesDataset
from dataset.UT_Zappos.loader import UTZapposDataset
from dataset.base_dataset import BaseTrainDataset, BaseEvalDataset
from dataset.cycle_sampler import CompositionCycleBatchSampler


class C_GQATrainDataset(CGQADataset, BaseTrainDataset): pass
class C_GQAEvalDataset(CGQADataset, BaseEvalDataset): pass

class MITStatesTrainDataset(MITStatesDataset, BaseTrainDataset): pass
class MITStatesEvalDataset(MITStatesDataset, BaseEvalDataset): pass

class UTZapposTrainDataset(UTZapposDataset, BaseTrainDataset): pass
class UTZapposEvalDataset(UTZapposDataset, BaseEvalDataset): pass


def make_dataset(dataset, root, train_split, eval_split, ow):
    """配置 train、eval dataset

    Args:
        dataset (str): "C_GQA" / "MIT_States" / "UT_Zappos"
        root (str): 数据集路径
        train_split (str): "train" / "test" / "val"
        eval_split (str): "train" / "test" / "val"
        ow (bool): 是否是开放世界
    
    Returns:
        train_dataset (BaseDataset)
        eval_dataset (BaseDataset)
    """
    train_class = {
        "C_GQA": C_GQATrainDataset,
        "MIT_States": MITStatesTrainDataset,
        "UT_Zappos": UTZapposTrainDataset,
    }[dataset]
    eval_class = {
        "C_GQA": C_GQAEvalDataset,
        "MIT_States": MITStatesEvalDataset,
        "UT_Zappos": UTZapposEvalDataset,
    }[dataset]

    train_dataset = train_class(root, train_split, ow)
    eval_dataset  = eval_class(root, eval_split, ow)
    return train_dataset, eval_dataset
