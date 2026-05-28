# from typing import Dict
# import numpy as np
# from scipy.stats import hmean

# import torch
# from torch import nn
# import torch.nn.functional as F

# from utils import vocab_logits


# class SetEvaluator(nn.Module):
#     def __init__(self, dataset, cfg):
#         super().__init__()
#         self.cfg = cfg
#         self.data = dataset
#         self.temperature = cfg.temperature

#         self.id_pair = dataset.vocabulary["id_pair"]
#         test_pair = (
#             dataset.vocabulary["train_pair"]["set"]
#             | dataset.vocabulary[f"{dataset.split}_pair"]["set"]
#         )
#         if cfg.ow:
#             mask = [1 for _ in dataset.vocabulary["pair"]["set"]]
#         else:
#             mask = [
#                 1 if pair in test_pair else 0
#                 for pair in dataset.vocabulary["pair"]["set"]
#             ]
#         self.closed_mask = torch.tensor(mask, dtype=torch.bool)
#         self.seen_mask = torch.tensor([
#             1 if pair in dataset.vocabulary["train_pair"]["set"] else 0
#             for pair in dataset.vocabulary["pair"]["set"]
#         ], dtype=bool)
    
#     def set_cls_vocab_embeddings(self, vocab_embed: tuple[torch.tensor]):
#         """Register full-vocabulary CLIP text embeddings (attr / obj / pair), built once before training"""
#         t_a, t_o, t_c = vocab_embed
#         self.register_buffer("cls_vocab_t_a", t_a, persistent=False)
#         self.register_buffer("cls_vocab_t_o", t_o, persistent=False)
#         self.register_buffer("cls_vocab_t_c", t_c, persistent=False)

#     def final_logits(self, res):
#         if self.cfg.auxiliary_loss:
#             output = res["output"][-1]
#         else:
#             output = res["output"]
#         a = output[:, 0, :]
#         o = output[:, 1, :]
#         epsilon = output[:, 2, :]

#         z_a = a
#         z_o = o
#         z_c = a + o + epsilon
    
#         logits_a = vocab_logits(z_a, self.cls_vocab_t_a, self.temperature)  # [B, K_a]
#         logits_o = vocab_logits(z_o, self.cls_vocab_t_o, self.temperature)  # [B, K_o]
#         logits_c = vocab_logits(z_c, self.cls_vocab_t_c, self.temperature)  # [B, K_c]

#         pred_a = F.softmax(logits_a, dim=-1)
#         pred_o = F.softmax(logits_o, dim=-1)

#         for i in range(logits_c.shape[-1]):
#             id_a = self.id_pair[i, 0]
#             id_o = self.id_pair[i, 1]

#             weighted_pred_a = 1 if not self.cfg.a_infer_weight else pred_a[:, id_a] * self.cfg.a_infer_weight
#             weighted_pred_o = 1 if not self.cfg.o_infer_weight else pred_o[:, id_o] * self.cfg.o_infer_weight

#             logits_c[:, i] = (
#                 logits_c[:, i] * self.cfg.c_infer_weight +
#                 weighted_pred_a * weighted_pred_o
#             )
#         return logits_c
    
#     def generate_predictions(self, score, bias=0.0, topk=1):  # (Batch, #pairs)
#         '''
#         Args:
#             scores: Output scores

#         Returns:
#             results: dict of results in 3 settings
#         '''
#         def get_pred_from_scores(_scores, topk):
#             """Given list of scores, returns top k attr and obj predictions
#             Check later
#             """
#             _, pair_pred = _scores.topk(topk, dim=1)
#             pair_pred = pair_pred.contiguous().view(-1)
#             attr_pred = self.id_pair[pair_pred][:, 0].view(-1, topk)
#             obj_pred  = self.id_pair[pair_pred][:, 1].view(-1, topk)
#             return (attr_pred, obj_pred)

#         results = {}
#         unbiased_score = score.clone()
#         mask = self.seen_mask.repeat(score.shape[0], 1)  # Repeat mask along pairs dimension
#         score[~mask] += bias  # Add bias to test pairs

#         mask = self.closed_mask.repeat(score.shape[0], 1)
#         closed_scores = score.clone()
#         closed_scores[~mask] = -1e10
#         closed_unbiased_score = unbiased_score.clone()  # unbiased_score.clone()
#         closed_unbiased_score[~mask] = -1e10
#         results.update({"biased": get_pred_from_scores(closed_scores, topk)})
#         results.update({"unbiased": get_pred_from_scores(closed_unbiased_score, topk)})
#         return results
    
#     def score_model(
#         self,
#         score,
#         bias=0.0,
#         topk=1,
#     ):
#         orig_score = score.clone()
#         result = self.generate_predictions(score, bias, topk)
#         result["score"] = orig_score
#         return result
    
#     def score_fast_model(self, scores, bias=0.0, topk=1):
#         '''
#         Wrapper function to call generate_predictions for manifold models
#         '''
#         # Repeat mask along pairs dimension
#         mask = self.seen_mask.repeat(scores.shape[0], 1)
#         scores[~mask] += bias  # Add bias to test pairs

#         mask = self.closed_mask.repeat(scores.shape[0], 1)
#         closed_scores = scores.clone()
#         closed_scores[~mask] = -1e10

#         # sort returns indices of k largest values
#         _, pair_pred = closed_scores.topk(topk, dim=1)

#         pair_pred = pair_pred.contiguous().view(-1)
#         attr_pred = self.id_pair[pair_pred][:, 0].view(-1, topk)
#         obj_pred = self.id_pair[pair_pred][:, 1].view(-1, topk)
#         return {
#             'biased': (attr_pred, obj_pred),
#         }

#     def evaluate_predictions(
#         self,
#         predictions,
#         all_gt,
#         logits,
#         topk=1,
#     ):
#         a_label = all_gt["a_label"]
#         o_label = all_gt["o_label"]
#         pairs = all_gt["c_label"]

#         train_pair_ids = {
#             self.data.vocabulary["pair"]["str2id"][pair]
#             for pair in self.data.vocabulary["train_pair"]["set"]
#         }
#         seen_ind, unseen_ind = [], []
#         for i in range(len(pairs)):
#             if int(pairs[i]) in train_pair_ids:
#                 seen_ind.append(i)
#             else:
#                 unseen_ind.append(i)

#         seen_ind = torch.LongTensor(seen_ind)
#         unseen_ind = torch.LongTensor(unseen_ind)

#         def _process(_scores):
#             # Top k pair accuracy
#             # Attribute, object and pair
#             attr_match = (
#                 a_label.unsqueeze(1).repeat(1, topk) == _scores[0][:, :topk]
#             )
#             obj_match = (
#                 o_label.unsqueeze(1).repeat(1, topk) == _scores[1][:, :topk]
#             )

#             # Match of object pair
#             match = (attr_match * obj_match).any(1).float()
#             attr_match = attr_match.any(1).float()
#             obj_match = obj_match.any(1).float()
#             # Match of seen and unseen pairs
#             seen_match = match[seen_ind]
#             unseen_match = match[unseen_ind]

#             return attr_match, obj_match, match, seen_match, unseen_match,

#         def _add_to_dict(_scores, type_name, stats):
#             base = [
#                 "_attr_match",
#                 "_obj_match",
#                 "_match",
#                 "_seen_match",
#                 "_unseen_match",
#             ]
#             for val, name in zip(_scores, base):
#                 stats[type_name + name] = val

#         stats = dict()

#         biased_scores = _process(predictions["biased"])
#         unbiased_scores = _process(predictions["unbiased"])
#         _add_to_dict(biased_scores, "biased", stats)
#         _add_to_dict(unbiased_scores, "unbiased", stats)

#         # Calculating AUC
#         scores = predictions["score"]
#         # getting score for each ground truth class
#         correct_scores = scores[torch.arange(scores.shape[0]), pairs][unseen_ind]

#         # Getting top predicted score for these unseen classes
#         max_seen_scores = predictions["score"][unseen_ind][:, self.seen_mask].topk(topk, dim=1)[
#             0][:, topk - 1]

#         # Getting difference between these scores
#         unseen_score_diff = max_seen_scores - correct_scores

#         # Getting matched classes at max bias for diff
#         unseen_matches = stats["biased_unseen_match"].bool()
#         correct_unseen_score_diff = unseen_score_diff[unseen_matches] - 1e-4

#         # sorting these diffs
#         correct_unseen_score_diff = torch.sort(correct_unseen_score_diff)[0]
#         magic_binsize = 20
#         # getting step size for these bias values
#         bias_skip = max(len(correct_unseen_score_diff) // magic_binsize, 1)
#         # Getting list
#         biaslist = correct_unseen_score_diff[::bias_skip]

#         seen_match_max = float(stats["biased_seen_match"].mean())
#         unseen_match_max = float(stats["biased_unseen_match"].mean())
#         seen_accuracy, unseen_accuracy = [], []

#         for bias in biaslist:
#             scores = logits.clone()
#             results = self.score_fast_model(scores, bias=bias, topk=topk)
#             results = results['biased']  # we only need biased
#             results = _process(results)
#             seen_match = float(results[3].mean())
#             unseen_match = float(results[4].mean())
#             seen_accuracy.append(seen_match)
#             unseen_accuracy.append(unseen_match)

#         seen_accuracy.append(seen_match_max)
#         unseen_accuracy.append(unseen_match_max)
#         seen_accuracy, unseen_accuracy = np.array(seen_accuracy), np.array(
#             unseen_accuracy
#         )
#         area = np.trapz(seen_accuracy, unseen_accuracy)

#         for key in stats:
#             stats[key] = float(stats[key].mean())

#         try:
#             harmonic_mean = hmean([seen_accuracy, unseen_accuracy], axis=0)
#         except BaseException:
#             harmonic_mean = 0

#         max_hm = np.max(harmonic_mean)
#         idx = np.argmax(harmonic_mean)
#         if idx == len(biaslist):
#             bias_term = 1e3
#         else:
#             bias_term = biaslist[idx]
#         stats["biasterm"] = float(bias_term)
#         stats["best_unseen"] = np.max(unseen_accuracy)
#         stats["best_seen"] = np.max(seen_accuracy)
#         stats["AUC"] = area
#         stats["hm_unseen"] = unseen_accuracy[idx]
#         stats["hm_seen"] = seen_accuracy[idx]
#         stats["best_hm"] = max_hm
#         return stats

#     def forward(
#         self,
#         logits,
#         all_gt,
#     ):
#         pred_res = self.score_model(logits, bias=1e3, topk=1)
#         a_acc = float(torch.mean(
#             (pred_res['unbiased'][0].squeeze(-1) == all_gt["a_label"]).float()
#         ))
#         o_acc = float(torch.mean(
#             (pred_res['unbiased'][1].squeeze(-1) == all_gt["o_label"]).float()
#         ))
#         res = self.evaluate_predictions(
#             pred_res,
#             all_gt,
#             logits,
#             topk=1,
#         )
#         res["a_acc"] = a_acc
#         res["o_acc"] = o_acc
#         return res


from typing import Dict
import numpy as np
from scipy.stats import hmean

import torch
from torch import nn
import torch.nn.functional as F

from utils import vocab_logits


class SetEvaluator(nn.Module):
    def __init__(self, dataset, cfg):
        super().__init__()
        self.cfg = cfg
        self.data = dataset
        self.temperature = cfg.temperature

        self.mode = dataset.mode
        self.id_pair = dataset.vocab[f"{self.mode}_id_pair"]
        self.seen_mask = dataset.seen_mask
    
    def set_cls_vocab_embeddings(self, vocab_embed: tuple[torch.tensor]):
        """Register full-vocabulary CLIP text embeddings (attr / obj / pair), built once before training"""
        t_a, t_o, t_c = vocab_embed
        self.register_buffer("cls_vocab_t_a", t_a, persistent=False)
        self.register_buffer("cls_vocab_t_o", t_o, persistent=False)
        self.register_buffer("cls_vocab_t_c", t_c, persistent=False)

    def final_logits(self, res):
        if self.cfg.auxiliary_loss:
            output = res["output"][-1]
        else:
            output = res["output"]
        a = output[:, 0, :]
        o = output[:, 1, :]
        epsilon = output[:, 2, :]

        z_a = a
        z_o = o
        z_c = a + o + epsilon
    
        logits_a = vocab_logits(z_a, self.cls_vocab_t_a, self.temperature)  # [B, K_a]
        logits_o = vocab_logits(z_o, self.cls_vocab_t_o, self.temperature)  # [B, K_o]
        logits_c = vocab_logits(z_c, self.cls_vocab_t_c, self.temperature)  # [B, K_c]

        pred_a = F.softmax(logits_a, dim=-1)
        pred_o = F.softmax(logits_o, dim=-1)

        for i in range(logits_c.shape[-1]):
            id_a = self.id_pair[i, 0]
            id_o = self.id_pair[i, 1]

            weighted_pred_a = 1 if not self.cfg.a_infer_weight else pred_a[:, id_a] * self.cfg.a_infer_weight
            weighted_pred_o = 1 if not self.cfg.o_infer_weight else pred_o[:, id_o] * self.cfg.o_infer_weight

            logits_c[:, i] = (
                logits_c[:, i] * self.cfg.c_infer_weight +
                weighted_pred_a * weighted_pred_o
            )
        return logits_c
    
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
            attr_pred = self.id_pair[pair_pred][:, 0].view(-1, topk)
            obj_pred  = self.id_pair[pair_pred][:, 1].view(-1, topk)
            return (attr_pred, obj_pred)

        results = {}
        logits = logits.clone()
        unbiased_score = logits.clone()
        mask = self.seen_mask.repeat(logits.shape[0], 1)  # Repeat mask along pairs dimension
        logits[~mask] += bias  # Add bias to test pairs

        closed_scores = logits.clone()
        closed_unbiased_score = unbiased_score.clone()
        results.update({"biased": get_pred_from_logits(closed_scores, topk)})
        results.update({"unbiased": get_pred_from_logits(closed_unbiased_score, topk)})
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
        result = self.generate_predictions(logits, bias, topk)
        result["score"] = orig_score
        return result
    
    def score_fast_model(self, scores, bias=0.0, topk=1):
        '''
        Wrapper function to call generate_predictions for manifold models
        '''
        mask = self.seen_mask.repeat(scores.shape[0], 1)
        scores[~mask] += bias  # Add bias to test pairs

        _, pair_pred = scores.topk(topk, dim=1)

        pair_pred = pair_pred.contiguous().view(-1)
        attr_pred = self.id_pair[pair_pred][:, 0].view(-1, topk)
        obj_pred = self.id_pair[pair_pred][:, 1].view(-1, topk)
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
        pairs = all_gt["c_label"]

        eval_pair = [(a, o) for a, o in pairs]
        seen_ind, unseen_ind = [], []
        for i in range(len(pairs)):
            pair = eval_pair[i]
            if pair in self.data.vocab["train_pair"]["set"]: seen_ind.append(i)
            else: unseen_ind.append(i)

        seen_ind = torch.LongTensor(seen_ind)
        unseen_ind = torch.LongTensor(unseen_ind)

        def _process(_scores):
            # Top k pair accuracy
            # Attribute, object and pair
            attr_match = (
                a_label.unsqueeze(1).repeat(1, topk) == _scores[0][:, :topk]
            )
            obj_match = (
                o_label.unsqueeze(1).repeat(1, topk) == _scores[1][:, :topk]
            )

            # Match of object pair
            match = (attr_match * obj_match).any(1).float()
            # Match of seen and unseen pairs
            seen_match = match[seen_ind]
            unseen_match = match[unseen_ind]

            return seen_match, unseen_match

        stats = dict()
        seen_match_tensor, unseen_match_tensor = _process(predictions["unbiased"])

        # Calculating AUC
        scores = predictions["score"]
        # getting score for each ground truth class
        correct_scores = scores[torch.arange(scores.shape[0]), pairs][unseen_ind]

        # Getting top predicted score for these unseen classes
        max_seen_scores = predictions["score"][unseen_ind][:, self.seen_mask].topk(topk, dim=1)[
            0][:, topk - 1]

        # Getting difference between these scores
        unseen_score_diff = max_seen_scores - correct_scores

        # Getting matched classes at max bias for diff
        unseen_matches = unseen_match_tensor.bool()
        correct_unseen_score_diff = unseen_score_diff[unseen_matches] - 1e-4

        # sorting these diffs
        correct_unseen_score_diff = torch.sort(correct_unseen_score_diff)[0]
        magic_binsize = 20
        # getting step size for these bias values
        bias_skip = max(len(correct_unseen_score_diff) // magic_binsize, 1)
        # Getting list
        biaslist = correct_unseen_score_diff[::bias_skip]

        seen_match_max = seen_match_tensor.mean().item()
        unseen_match_max = unseen_match_tensor.mean().item()
        seen_accuracy, unseen_accuracy = [], []

        for bias in biaslist:
            scores = logits.clone()
            results = self.score_fast_model(scores, bias=bias, topk=topk)
            results = results['biased']  # we only need biased

            seen_match, unseen_match = _process(results)
            seen_accuracy.append(seen_match.mean().item())
            unseen_accuracy.append(unseen_match.mean().item())

        seen_accuracy.append(seen_match_max)
        unseen_accuracy.append(unseen_match_max)
        seen_accuracy, unseen_accuracy = np.array(seen_accuracy), np.array(
            unseen_accuracy
        )
        area = np.trapz(seen_accuracy, unseen_accuracy)

        try:
            harmonic_mean = hmean([seen_accuracy, unseen_accuracy], axis=0)
        except BaseException:
            harmonic_mean = 0

        max_hm = np.max(harmonic_mean)
        stats["best_unseen"] = np.max(unseen_accuracy)
        stats["best_seen"] = np.max(seen_accuracy)
        stats["AUC"] = area
        stats["best_hm"] = max_hm
        return stats

    def forward(self, logits, all_gt):
        """
        Args:
            logits: [B, N], B 是测试样本数量，N 是当前任务的所有测试组合，闭世界任务中 N 为测试集，开世界任务中 N 为属性和对象的笛卡尔积
            all_gt: {
                "a_label": torch.tensor(int),  # [B], B 是测试样本数量
                "o_label": torch.tensor(int),  # [B]
                "c_label": torch.tensor(int),  # [B]
            }
        """
        pred_res = self.score_model(logits, bias=1e3, topk=1)
        # a_acc = float(torch.mean(
        #     (pred_res['unbiased'][0].squeeze(-1) == all_gt["a_label"]).float()
        # ))
        # o_acc = float(torch.mean(
        #     (pred_res['unbiased'][1].squeeze(-1) == all_gt["o_label"]).float()
        # ))
        res = self.evaluate_predictions(pred_res, all_gt, logits, 1)
        # res["a_acc"] = a_acc
        # res["o_acc"] = o_acc
        return res


