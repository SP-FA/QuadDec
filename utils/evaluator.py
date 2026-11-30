import numpy as np

if hasattr(np, 'trapezoid'): _trapz = np.trapezoid
else:                        _trapz = np.trapz

import torch
from torch import nn
import torch.nn.functional as F

from utils import vocab_logits


# 评估指标的固定返回顺序。所有 rank 都按这个顺序比较 / 广播「最佳模型」决策，
# 避免依赖 dict 顺序或对象广播。
EVAL_METRIC_KEYS = (
    "AUC", "HM", "Seen", "Unseen",
    "a_acc", "o_acc", "a_head_acc", "o_head_acc",
    "c_head_acc", "cls_head_acc",
)


class SetEvaluator(nn.Module):
    def __init__(self, dataset, cfg):
        super().__init__()
        self.cfg = cfg
        self.data = dataset
        self.temperature = cfg.temperature

        self.register_buffer("all_id_pair", dataset.vocab["all_id_pair"])
        self.register_buffer("seen_mask", dataset.seen_mask)
        self.register_buffer("close_mask", dataset.close_mask)

    def set_vocab_embeddings(self, vocab_embed: tuple[torch.tensor]):
        """Register full-vocabulary CLIP text embeddings (attr / obj / pair), built once before training"""
        t_a, t_o, t_c = vocab_embed
        self.register_buffer("vocab_t_a", t_a, persistent=False)
        self.register_buffer("vocab_t_o", t_o, persistent=False)
        self.register_buffer("vocab_t_c", t_c, persistent=False)

    def final_logits(self, res):
        output_v = res["output_v"]

        a = output_v[:, 0, :]
        o = output_v[:, 1, :]
        c = output_v[:, 2, :]

        z_a = a
        z_o = o
        z_c = c

        # prompt 开启时优先使用模型 forward 里按最新 prompt 重算的词表特征
        t_a = res.get("vocab_t_a", self.vocab_t_a)
        t_o = res.get("vocab_t_o", self.vocab_t_o)
        t_c = res.get("vocab_t_c", self.vocab_t_c)

        logits_a = vocab_logits(z_a, t_a, self.temperature)  # [B, K_a]
        logits_o = vocab_logits(z_o, t_o, self.temperature)  # [B, K_o]
        logits_c = vocab_logits(z_c, t_c, self.temperature)  # [B, K_c]
        logits_c_head = logits_c.clone()  # 仅用于 Comp Head Acc 诊断

        # CLS image embedding → text pair direct logits (CLIP zero-shot prior).
        # 参考 CIA-CZSL / CSP: img_cls @ t_pair provides a calibrated baseline
        # that generalises to unseen compositions.
        img_cls = res.get("img_cls")
        cls_weight = self.cfg.get("cls_infer_weight", 0.0)
        # Always compute logits_pair for cls_head_acc diagnostics;
        # only combine into the final pair logits when cls_weight != 0.
        if img_cls is not None:
            logits_pair = vocab_logits(img_cls, t_c, self.temperature)  # [B, K_c]
        else:
            logits_pair = None

        pred_a = F.softmax(logits_a, dim=-1)
        pred_o = F.softmax(logits_o, dim=-1)

        # 向量化融合：logits_c[:, i] = logits_c[:, i] * c_w + a_post(o_post)
        # a/o_infer_weight 为 0 时退化为常数 1（保持原有语义）。
        w_a = self.cfg.a_infer_weight
        w_o = self.cfg.o_infer_weight
        ids_a = self.all_id_pair[:, 0]
        ids_o = self.all_id_pair[:, 1]
        if w_a:
            a_post = pred_a[:, ids_a] * w_a
        else:
            a_post = 1
        if w_o:
            o_post = pred_o[:, ids_o] * w_o
        else:
            o_post = 1
        logits_c = logits_c * self.cfg.c_infer_weight + a_post * o_post

        # WiSE-FT logit interpolation: ensemble model logits with CLIP zero-shot pair logits.
        # α=1 → pure model; α=0 → pure zero-shot CLIP.
        wise_ft_alpha = self.cfg.get("wise_ft_alpha", 1.0)
        if logits_pair is not None and wise_ft_alpha < 1.0:
            logits_c = wise_ft_alpha * logits_c + (1.0 - wise_ft_alpha) * logits_pair

        if logits_pair is not None:
            logits_c = logits_c + logits_pair * cls_weight
        return {
            "pair": logits_c,
            "attr": logits_a,
            "obj": logits_o,
            "comp_head": logits_c_head,
            "pair_cls": logits_pair,  # CLS image → text pair zero-shot logits (None if disabled)
        }
    
    def generate_predictions(self, logits, bias=0.0, topk=1):
        '''
        Args:
            logits: [B, N]

        Returns:
            results: dict of results in 3 settings
        '''
        def get_pred_from_logits(_logits, topk):
            """Given list of logits, returns top k attr and obj predictions
            """
            _, pair_pred = _logits.topk(topk, dim=1)
            pair_pred = pair_pred.contiguous().view(-1)
            attr_pred = self.all_id_pair[pair_pred][:, 0].view(-1, topk)
            obj_pred  = self.all_id_pair[pair_pred][:, 1].view(-1, topk)
            return (attr_pred, obj_pred)

        results = {}
        orig_logits = logits.clone()
        mask = self.seen_mask.repeat(logits.shape[0], 1)  # Repeat mask along pairs dimension
        logits[~mask] += bias  # Add bias to test pairs

        mask = self.close_mask.repeat(logits.shape[0], 1)
        closed_logits = logits.clone()
        closed_logits[~mask] = -1e10  # Add bias to non-close pairs
        closed_orig_logits = orig_logits.clone()
        closed_orig_logits[~mask] = -1e10
        results.update({"biased": get_pred_from_logits(closed_logits, topk)})
        results.update({"unbiased": get_pred_from_logits(closed_orig_logits, topk)})
        return results
    
    def score_model(self, logits, bias=0.0, topk=1):
        """
        Args:
            logits: [B, N]
        
        Returns:
            result: {
                "biased": ([B, k], [B, k]), top k attr - obj pairs
                "unbiased":  ([B, k], [B, k])
                "score": torch.tensor,  # [B, N], score = logits
            }
        """
        orig_score = logits.clone()
        res = self.generate_predictions(logits.clone(), bias, topk)
        res["score"] = orig_score
        return res
    
    def score_fast_model(self, logits, bias=0.0, topk=1):
        '''
        Wrapper function to call generate_predictions for manifold models
        '''
        mask = self.seen_mask.repeat(logits.shape[0], 1)
        logits[~mask] += bias  # Add bias to test pairs

        mask = self.close_mask.repeat(logits.shape[0], 1)
        closed_logits = logits.clone()
        closed_logits[~mask] = -1e10  # Add bias to non-close

        _, pair_pred = closed_logits.topk(topk, dim=1)

        pair_pred = pair_pred.contiguous().view(-1)
        attr_pred = self.all_id_pair[pair_pred][:, 0].view(-1, topk)
        obj_pred = self.all_id_pair[pair_pred][:, 1].view(-1, topk)
        return {
            'biased': (attr_pred, obj_pred),
        }

    def evaluate_predictions(
        self,
        predictions,
        all_gt,
        logits,
        topk=1,
    ):
        a_label = all_gt["a_label"]
        o_label = all_gt["o_label"]
        c_label = all_gt["c_label"]

        pairs = [self.data.vocab["all_pair"]["id2str"][idx] for idx in c_label]
        seen_ind, unseen_ind = [], []
        for i in range(len(c_label)):
            pair = pairs[i]
            if pair in self.data.vocab["train_pair"]["set"]: seen_ind.append(i)
            else:                                          unseen_ind.append(i)

        seen_ind = torch.LongTensor(seen_ind)
        unseen_ind = torch.LongTensor(unseen_ind)

        def _process(_scores):
            # Top k pair accuracy
            # Attribute, object and pair
            attr_match = (a_label.unsqueeze(1).repeat(1, topk) == _scores[0][:, :topk])
            obj_match = (o_label.unsqueeze(1).repeat(1, topk) == _scores[1][:, :topk])

            # Match of object pair
            match = (attr_match * obj_match).any(1).float()
            attr_match = attr_match.any(1).float()
            obj_match = obj_match.any(1).float()
            # Match of seen and unseen pairs
            seen_match = match[seen_ind]
            unseen_match = match[unseen_ind]

            return seen_match, unseen_match

        def _add_to_dict(_scores, type_name, stats):
            base = [
                "_seen_match",
                "_unseen_match",
            ]
            for val, name in zip(_scores, base):
                stats[type_name + name] = val

        stats = dict()
        closed_scores = _process(predictions["biased"])

        _add_to_dict(closed_scores, "biased", stats)

        # Calculating AUC
        scores = predictions["score"]
        # getting score for each ground truth class
        correct_scores = scores[torch.arange(scores.shape[0]), c_label][unseen_ind]

        # Getting top predicted score for these unseen classes
        max_seen_scores = predictions["score"][unseen_ind][:, self.seen_mask].topk(topk, dim=1)[
            0][:, topk - 1]

        # Getting difference between these scores
        unseen_score_diff = max_seen_scores - correct_scores

        # Getting matched classes at max bias for diff
        unseen_matches = stats["biased_unseen_match"].bool()
        correct_unseen_score_diff = unseen_score_diff[unseen_matches] - 1e-4

        # sorting these diffs
        correct_unseen_score_diff = torch.sort(correct_unseen_score_diff)[0]
        magic_binsize = 20
        # getting step size for these bias values
        bias_skip = max(len(correct_unseen_score_diff) // magic_binsize, 1)
        # Getting list
        biaslist = correct_unseen_score_diff[::bias_skip]

        seen_match_max = float(stats["biased_seen_match"].mean())
        unseen_match_max = float(stats["biased_unseen_match"].mean())
        seen_accuracy, unseen_accuracy = [], []

        for bias in biaslist:
            results = self.score_fast_model(logits.clone(), bias=bias, topk=topk)
            results = results['biased']  # we only need biased

            results = _process(results)
            seen_accuracy.append(float(results[0].mean()))
            unseen_accuracy.append(float(results[1].mean()))

        seen_accuracy.append(seen_match_max)
        unseen_accuracy.append(unseen_match_max)
        seen_accuracy = np.array(seen_accuracy)
        unseen_accuracy = np.array(unseen_accuracy)
        area = _trapz(seen_accuracy, unseen_accuracy)

        # hmean needs strictly positive inputs; fall back to the element-wise
        # harmonic mean with zero denominators treated as zero so the reported
        # HM stays comparable across runs.
        with np.errstate(divide="ignore", invalid="ignore"):
            harmonic_mean = np.where(
                (seen_accuracy > 0) & (unseen_accuracy > 0),
                2 * seen_accuracy * unseen_accuracy
                / (seen_accuracy + unseen_accuracy),
                0.0,
            )

        return {
            "Unseen": np.max(unseen_accuracy),
            "Seen": np.max(seen_accuracy),
            "HM": np.max(harmonic_mean),
            "AUC": area,
        }

    def forward(self, logits, all_gt, logits_a=None, logits_o=None, logits_c=None, logits_c_cls=None):
        """
        Args:
            logits: [B, N], B 是测试样本数量，N 是当前任务的所有测试组合，闭世界任务中 N 为测试集，开世界任务中 N 为属性和对象的笛卡尔积
            all_gt: {
                "a_label": torch.tensor(int),  # [B], B 是测试样本数量
                "o_label": torch.tensor(int),  # [B]
                "c_label": torch.tensor(int),  # [B]
            }
            logits_a: [B, K_a]，可选，属性头的原始 logits，用于计算属性头自身的 top-1 准确率
            logits_o: [B, K_o]，可选，对象头的原始 logits，用于计算对象头自身的 top-1 准确率
            logits_c: [B, K_c]，可选，组合头 (epsilon) 的原始 logits，用于计算组合头自身的 top-1 准确率
            logits_c_cls: [B, K_c]，可选，CLS image → text pair 零样本 logits，用于诊断 CLIP 先验贡献
        """
        pred_res = self.score_model(logits, bias=1e3, topk=1)
        a_acc = float(torch.mean(
            (pred_res['unbiased'][0].squeeze(-1) == all_gt["a_label"]).float()
        ))
        o_acc = float(torch.mean(
            (pred_res['unbiased'][1].squeeze(-1) == all_gt["o_label"]).float()
        ))
        res = self.evaluate_predictions(pred_res, all_gt, logits, 1)
        # 先补齐所有指标键（不可用的记为 nan），保证 train.py 用固定顺序比较
        res.update({k: float("nan") for k in EVAL_METRIC_KEYS if k not in res})
        res["a_acc"] = a_acc
        res["o_acc"] = o_acc
        if logits_a is not None:
            res["a_head_acc"] = float(torch.mean(
                (logits_a.argmax(dim=-1) == all_gt["a_label"]).float()
            ))
        if logits_o is not None:
            res["o_head_acc"] = float(torch.mean(
                (logits_o.argmax(dim=-1) == all_gt["o_label"]).float()
            ))
        if logits_c is not None:
            res["c_head_acc"] = float(torch.mean(
                (logits_c.argmax(dim=-1) == all_gt["c_label"]).float()
            ))
        if logits_c_cls is not None:
            res["cls_head_acc"] = float(torch.mean(
                (logits_c_cls.argmax(dim=-1) == all_gt["c_label"]).float()
            ))
        return res
