import torch
import torch.nn as nn
from torch.nn.modules.loss import CrossEntropyLoss

from utils import vocab_logits


def logit_adjust(logits: torch.Tensor, tau: float, freq: torch.Tensor) -> torch.Tensor:
    """Debias logits by the training prior: logits + tau * log(freq)."""
    prior = freq.to(logits.device).clamp_min(1e-8)
    return logits + tau * torch.log(prior)  # + because log(prior) < 0


def classification_loss(
    out: torch.Tensor,
    t_a, t_o, t_c: torch.Tensor,
    attr_label: torch.Tensor,
    obj_label: torch.Tensor,
    comp_label: torch.Tensor,
    temperature: float = 0.07,
    label_smoothing: float = 0.0,
    logit_adjustment: dict | None = None,
) -> torch.Tensor:
    """Full-vocabulary classification: sum of attr / obj / comp cross-entropy.

    Args:
        out: [B, 3, C]  (attr, obj, comp features)
        t_a/t_o/t_c: [K, C]  CLIP text embeddings
        attr_label, obj_label, comp_label: [B] long, aligned with the vocabs
        label_smoothing: label-smoothing factor (0 = none).  Applied only when
            logit_adjustment is None (incompatible with manual logit adjustment).
        logit_adjustment: optional dict with keys 'tau' (float) and 'freqs'
            (tuple of (freq_a, freq_o, freq_c), each a tensor of per-class
            training frequencies).  When set, logits are debiased as
            logits + tau * log(freq) per task before CE (Menon et al., 2021).
    """
    z_a = out[:, 0, :]
    z_o = out[:, 1, :]
    z_c = out[:, 2, :]

    def _ce(logits, targets, freq=None):
        if logit_adjustment is not None:
            tau = logit_adjustment["tau"]
            # Clip freq to avoid log(0)
            prior = freq.to(logits.device).clamp_min(1e-8)
            logits = logits + tau * torch.log(prior)  # + because log(prior) < 0
        return CrossEntropyLoss(label_smoothing=label_smoothing)(logits, targets)

    if logit_adjustment is not None:
        freq_a, freq_o, freq_c = logit_adjustment["freqs"]
    else:
        freq_a = freq_o = freq_c = None

    l_a = _ce(vocab_logits(z_a, t_a, temperature), attr_label, freq_a)
    l_o = _ce(vocab_logits(z_o, t_o, temperature), obj_label, freq_o)
    l_c = _ce(vocab_logits(z_c, t_c, temperature), comp_label, freq_c)
    return l_a, l_o, l_c


class SetCriterion(nn.Module):
    """Shared base for the model-specific criteria (vocab buffers only)."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

    def set_vocab_embeddings(self, vocab_embed) -> None:
        """Register full-vocabulary CLIP text embeddings, built once before training."""
        t_a, t_o, t_c = vocab_embed
        self.register_buffer("vocab_t_a", t_a, persistent=False)
        self.register_buffer("vocab_t_o", t_o, persistent=False)
        self.register_buffer("vocab_t_c", t_c, persistent=False)

    def _vocab_tensors(self, res):
        """优先使用模型 forward 里按最新 prompt 重算的词表特征，回退到 buffer。

        prompt 模式下模型保证：训练 forward 返回的 ``vocab_t_c`` 按 train_id_pair
        行序（与 batch 的 pair_label 对齐），评估 forward 返回的按 all_id_pair
        行序；buffer 回退路径本身也按 train_pair 行序，因此这里无需再做索引映射。
        """
        return (
            res.get("vocab_t_a", self.vocab_t_a),
            res.get("vocab_t_o", self.vocab_t_o),
            res.get("vocab_t_c", self.vocab_t_c),
        )
