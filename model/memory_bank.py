"""PaDiM-style patch memory bank for CORE (separate attr / obj variant).

For every selected ViT layer the bank keeps one **shared** covariance of patch
descriptors plus per-class Gaussian means.  Attribute and object live in two
independent banks, and their per-class scores are added:

    score[pair (a, o)] = score_attr(a) + score_obj(o)
    bias[pair (a, o)]  = alpha * zscore( score[pair] )   (observed classes only)

The bank is built online from the model's own pseudo-labels, so it can only
sharpen decisions the model already makes.

Port of ``feat/memory-bank-separate-core`` onto ``core_scheme3_gqa_twostage``,
then revised (v2) according to the plan in
``docs/memory_bank_branch_analysis.md``:

  S6   ``score_mode`` selects how a class is scored:

         "loglik"   -0.5 * d^2          chi-square log-likelihood (default)
         "lda"       x^T A mu - 0.5 mu^T A mu
                                        linear (dot-product) form; identical
                                        to "loglik" up to a per-row constant
                                        -0.5 x^T A x, so ranking is preserved
         "distance"  d = sqrt(d^2)      legacy behaviour

       "loglik" / "lda" are the principled ones: they put the bank on a
       log-probability scale, so adding it to ``cos(z, t) / temperature`` is
       a Bayesian fusion of two log-likelihoods instead of adding an
       unbounded, unitless distance.

  S4   Per-row z-scoring over the *observed* classes only.  After z-scoring
       alpha has the meaning "one standard deviation of the bank score", and
       unobserved classes land on the row mean (0) instead of receiving a
       large positive reward, which is what the old ``-alpha * d * valid``
       did (P9).

  S7   Relative ridge: ``cov += epsilon * trace(cov) / D * I``.  The old
       absolute ``+ epsilon * I`` was near-no-op for unnormalised CLIP
       features and is meaningless after S8.

  S8   Optional L2 normalisation of patch descriptors on both write and
       query, matching the ``F.normalize`` inside ``vocab_logits``.

  S17  Optional per-layer weights (attention mass of the selected patches),
       instead of giving all 12 layers an equal share.  The model's own
       attention is concentrated on ~2 layers (``layer_foc`` in the logs), so
       equal weighting dilutes the signal.

  S18  Optional per-patch weights (attention score of each selected patch),
       instead of a plain ``mean`` over the top-K.

  S12  Cross-rank synchronisation of the sufficient statistics, using
       **deltas** so repeated ``all_reduce`` does not double count.

Layer identity is positional: bank layer ``l`` is the ``l``-th selected ViT
layer in ascending layer order.  ``layer_indices`` is persisted with the bank
and validated on load, because the bank itself cannot tell layers apart.
"""
from typing import Dict, List, Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F

_SCORE_MODES = ("loglik", "lda", "distance")


class PatchMemoryBank:
    """Per-layer Gaussian bank over patch descriptors (attribute + object)."""

    def __init__(
        self,
        dim: int,
        n_layers: int,
        n_attrs: int,
        n_objs: int,
        epsilon: float = 0.1,
        topk: int = 10,
        layer_indices: Optional[List[int]] = None,
        refresh_every: int = 1,
        l2norm: bool = True,
        score_mode: str = "loglik",
        row_zscore: bool = True,
    ):
        self.dim = int(dim)
        self.n_layers = int(n_layers)
        self.n_attrs = int(n_attrs)
        self.n_objs = int(n_objs)
        self.epsilon = float(epsilon)
        self.topk = int(topk)
        self.layer_indices = (
            [int(i) for i in layer_indices] if layer_indices is not None else None
        )
        self.refresh_every = max(1, int(refresh_every))
        self.l2norm = bool(l2norm)
        self.row_zscore = bool(row_zscore)
        if score_mode not in _SCORE_MODES:
            raise ValueError(
                f"score_mode must be one of {_SCORE_MODES}, got {score_mode!r}"
            )
        self.score_mode = str(score_mode)
        self.device: Optional[torch.device] = None
        self.reset()

    # ------------------------------------------------------------------ #
    # lifecycle
    # ------------------------------------------------------------------ #
    def reset(self):
        """Drop every statistic (cold start)."""
        self.built = False
        self._n_updates = 0
        self._dirty = False
        self.device = None
        # Snapshot of the last cross-rank synchronised statistics.  Used to
        # all-reduce only the delta, so syncing twice does not double count.
        self._synced = None

        self.global_N: Dict[int, torch.Tensor] = {
            l: torch.zeros(()) for l in range(self.n_layers)
        }
        self.global_sum: Dict[int, torch.Tensor] = {
            l: torch.zeros(self.dim) for l in range(self.n_layers)
        }
        self.global_sum_sq: Dict[int, torch.Tensor] = {
            l: torch.zeros(self.dim, self.dim) for l in range(self.n_layers)
        }
        self.class_N: Dict[int, Dict[str, torch.Tensor]] = {
            l: {
                "attr": torch.zeros(self.n_attrs),
                "obj": torch.zeros(self.n_objs),
            }
            for l in range(self.n_layers)
        }
        self.class_sum: Dict[int, Dict[str, torch.Tensor]] = {
            l: {
                "attr": torch.zeros(self.n_attrs, self.dim),
                "obj": torch.zeros(self.n_objs, self.dim),
            }
            for l in range(self.n_layers)
        }

        # Derived quantities (rebuilt by refresh()).
        self.cov_inv: Dict[int, torch.Tensor] = {}
        # whiten[l][key] = (M, q, valid)
        #   M = mu @ A            [C, D]
        #   q = diag(mu A mu^T)   [C]
        #   valid = class has samples
        self.whiten: Dict[int, Dict[str, tuple]] = {}

    def _ensure_device(self, device: torch.device):
        if self.device is not None and self.device == device:
            return
        for l in range(self.n_layers):
            self.global_N[l] = self.global_N[l].to(device)
            self.global_sum[l] = self.global_sum[l].to(device)
            self.global_sum_sq[l] = self.global_sum_sq[l].to(device)
            for key in ("attr", "obj"):
                self.class_N[l][key] = self.class_N[l][key].to(device)
                self.class_sum[l][key] = self.class_sum[l][key].to(device)
        self.cov_inv = {l: v.to(device) for l, v in self.cov_inv.items()}
        self.whiten = {
            l: {
                key: tuple(t.to(device) for t in entry)
                for key, entry in layer_entry.items()
            }
            for l, layer_entry in self.whiten.items()
        }
        if self._synced is not None:
            self._synced = {
                k: (v.to(device) if torch.is_tensor(v) else v)
                for k, v in self._synced.items()
            }
        self.device = device

    # ------------------------------------------------------------------ #
    # accumulation
    # ------------------------------------------------------------------ #
    def _prep(self, x: torch.Tensor) -> torch.Tensor:
        """Detach, cast and optionally L2-normalise patch descriptors."""
        x = x.detach().float()
        if self.l2norm:
            norm = x.norm(dim=-1, keepdim=True)
            x = torch.where(norm > 1e-12, x / norm, torch.zeros_like(x))
        return x

    @torch.no_grad()
    def update_batch(
        self,
        attr_patches: torch.Tensor,   # [B, L, K, D]
        obj_patches: torch.Tensor,    # [B, L, K, D]
        attr_labels: torch.Tensor,    # [B]
        obj_labels: torch.Tensor,     # [B]
        attr_mask: Optional[torch.Tensor] = None,  # [B, L, K] bool
        obj_mask: Optional[torch.Tensor] = None,   # [B, L, K] bool
    ):
        """Accumulate one batch of selected patches.

        ``attr_labels`` / ``obj_labels`` are pseudo-labels (the attribute /
        object head argmax).  ``attr_mask`` / ``obj_mask`` optionally mark
        valid patch positions (False = dummy, contributes nothing).
        """
        B, L, K, D = attr_patches.shape
        if D != self.dim:
            raise ValueError(
                f"patch dim {D} does not match bank dim {self.dim}"
            )
        device = attr_patches.device
        self._ensure_device(device)

        a = self._prep(attr_patches)
        o = self._prep(obj_patches)
        aid = attr_labels.to(device=device, dtype=torch.long)
        oid = obj_labels.to(device=device, dtype=torch.long)

        # Apply mask: zero out dummy patches so they don't affect sums
        if attr_mask is not None:
            a = a * attr_mask.to(a.dtype).unsqueeze(-1)
            a_cnt = attr_mask.to(a.dtype).sum(dim=2)      # [B, L]
        else:
            a_cnt = a.new_full((B, L), float(K))
        if obj_mask is not None:
            o = o * obj_mask.to(o.dtype).unsqueeze(-1)
            o_cnt = obj_mask.to(o.dtype).sum(dim=2)       # [B, L]
        else:
            o_cnt = o.new_full((B, L), float(K))

        a_sum = a.sum(dim=2)  # [B, L, D]
        o_sum = o.sum(dim=2)  # [B, L, D]

        for l in range(min(L, self.n_layers)):
            self.class_sum[l]["attr"].index_add_(0, aid, a_sum[:, l])
            self.class_N[l]["attr"].index_add_(0, aid, a_cnt[:, l])
            self.class_sum[l]["obj"].index_add_(0, oid, o_sum[:, l])
            self.class_N[l]["obj"].index_add_(0, oid, o_cnt[:, l])

            # Global stats: only count non-dummy patches
            am = a[:, l].reshape(-1, D)
            om = o[:, l].reshape(-1, D)
            # Non-zero rows are valid patches (zero rows are dummies)
            a_valid = (am.abs().sum(dim=-1) > 1e-12) if (attr_mask is not None) else None
            o_valid = (om.abs().sum(dim=-1) > 1e-12) if (obj_mask is not None) else None
            if a_valid is not None and o_valid is not None:
                all_p = torch.cat([am[a_valid], om[o_valid]], dim=0)
            elif a_valid is not None:
                all_p = torch.cat([am[a_valid], om], dim=0)
            elif o_valid is not None:
                all_p = torch.cat([am, om[o_valid]], dim=0)
            else:
                all_p = torch.cat([am, om], dim=0)
            self.global_N[l] += all_p.shape[0]
            self.global_sum[l] += all_p.sum(dim=0)
            self.global_sum_sq[l] += all_p.t() @ all_p

        self._n_updates += 1
        self.built = True
        self._dirty = True
        if self._n_updates == 1 or self._n_updates % self.refresh_every == 0:
            self.refresh()

    @torch.no_grad()
    def refresh(self):
        """Rebuild covariance inverses and whitened class means."""
        if not self._dirty:
            return
        eye = None
        for l in range(self.n_layers):
            N = float(self.global_N[l].item())
            if N < 2:
                self.cov_inv.pop(l, None)
                self.whiten.pop(l, None)
                continue

            mu_g = self.global_sum[l] / N
            cov = (self.global_sum_sq[l] - N * torch.outer(mu_g, mu_g)) / (N - 1)
            cov = 0.5 * (cov + cov.t())
            if eye is None or eye.shape[0] != cov.shape[0]:
                eye = torch.eye(cov.shape[0], device=cov.device, dtype=cov.dtype)

            # S7: relative ridge, scaled by the mean prior variance so that
            # epsilon means "this fraction of the average per-dim variance".
            avg_var = cov.diagonal().mean().clamp_min(0.0)
            ridge = self.epsilon * avg_var
            if not torch.isfinite(ridge) or ridge <= 0:
                ridge = cov.diagonal().mean().clamp_min(1e-6) * 1e-3
            cov = cov + ridge * eye

            # Invert through an eigendecomposition and floor the spectrum:
            # after S8 the descriptors are L2-normalised, so the covariance is
            # rank-deficient on the first few batches (fewer samples than
            # dims) and ``inv`` would silently return inf/NaN instead of
            # raising.  A floored pseudo-inverse is exact on the well-conditioned
            # directions and bounded (== ridge) on the null space.
            evals, evecs = torch.linalg.eigh(cov)
            evals = evals.clamp_min(ridge)
            A = (evecs * evals.reciprocal().unsqueeze(0)) @ evecs.t()
            if not torch.isfinite(A).all():
                self.cov_inv.pop(l, None)
                self.whiten.pop(l, None)
                continue
            self.cov_inv[l] = A

            entry = {}
            for key in ("attr", "obj"):
                n = self.class_N[l][key]
                valid = n > 0
                mu = self.class_sum[l][key] / n.clamp(min=1.0).unsqueeze(-1)
                mu = torch.where(valid.unsqueeze(-1), mu, torch.zeros_like(mu))
                M = mu @ A                       # [C, D]
                q = (M * mu).sum(dim=-1)         # [C]
                entry[key] = (M, q, valid)
            self.whiten[l] = entry

        self._dirty = False

    def _sync_tensor_keys(self) -> List[str]:
        keys = ["global_N", "global_sum", "global_sum_sq",
                "class_N_attr", "class_sum_attr", "class_N_obj", "class_sum_obj"]
        return keys

    def _flat_stats(self) -> Dict[str, torch.Tensor]:
        """Flatten every sufficient statistic into a dict of tensors."""
        out = {}
        for l in range(self.n_layers):
            out[f"global_N_{l}"] = self.global_N[l].reshape(1)
            out[f"global_sum_{l}"] = self.global_sum[l]
            out[f"global_sum_sq_{l}"] = self.global_sum_sq[l]
            for key in ("attr", "obj"):
                out[f"class_N_{l}_{key}"] = self.class_N[l][key]
                out[f"class_sum_{l}_{key}"] = self.class_sum[l][key]
        return out

    def _load_flat_stats(self, flat: Dict[str, torch.Tensor]):
        for l in range(self.n_layers):
            self.global_N[l] = flat[f"global_N_{l}"].reshape(())
            self.global_sum[l] = flat[f"global_sum_{l}"]
            self.global_sum_sq[l] = flat[f"global_sum_sq_{l}"]
            for key in ("attr", "obj"):
                self.class_N[l][key] = flat[f"class_N_{l}_{key}"]
                self.class_sum[l][key] = flat[f"class_sum_{l}_{key}"]

    @torch.no_grad()
    def sync_stats(self):
        """All-reduce the sufficient statistics across ranks (S12).

        Only the *delta* since the previous sync is reduced, so calling this
        repeatedly accumulates correctly instead of summing the same global
        statistics over and over.
        """
        if not (dist.is_available() and dist.is_initialized()):
            return
        if dist.get_world_size() <= 1:
            return

        flat = self._flat_stats()
        base = self._synced
        delta = {}
        for k, v in flat.items():
            if base is None:
                delta[k] = v.clone()
            else:
                delta[k] = v - base[k]

        for v in delta.values():
            dist.all_reduce(v, op=dist.ReduceOp.SUM)

        for k, v in delta.items():
            flat[k] = (base[k] + v) if base is not None else v
        self._load_flat_stats(flat)
        self._synced = {k: v.clone() for k, v in flat.items()}

        self._dirty = True
        self.refresh()

    # ------------------------------------------------------------------ #
    # inference
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def _class_scores(
        self,
        per_layer_patches: torch.Tensor,
        bank_key: str,
        layer_weights: Optional[torch.Tensor] = None,
        patch_weights: Optional[torch.Tensor] = None,
    ) -> tuple:
        """Score every class with the selected layers / patches.

        Args:
            per_layer_patches: [B, L, K, D]
            bank_key:          "attr" | "obj"
            layer_weights:     [B, L] or None.  Normalised layer importance
                               (S17).  None -> uniform over ready layers.
            patch_weights:     [B, L, K] or None.  Normalised patch importance
                               (S18).  None -> uniform mean over the K patches.

        Returns:
            score: [B, C]  d^2 / log-likelihood score / linear LDA score,
                           depending on ``score_mode``.  Zero for classes
                           without samples.
            valid: [C]     bool, class has at least one sample.
        """
        B = per_layer_patches.shape[0]
        device = per_layer_patches.device
        n_classes = self.n_attrs if bank_key == "attr" else self.n_objs

        acc = torch.zeros(B, n_classes, device=device, dtype=torch.float32)
        w_sum = torch.zeros(B, device=device, dtype=torch.float32)
        valid = torch.zeros(n_classes, device=device, dtype=torch.float32)

        L = min(per_layer_patches.shape[1], self.n_layers)
        for l in range(L):
            entry = self.whiten.get(l)
            A = self.cov_inv.get(l)
            if entry is None or A is None or bank_key not in entry:
                continue
            M, q, class_valid = entry[bank_key]

            # S8: query descriptors must live in the same space as the ones
            # stored by ``update_batch`` (both go through ``_prep``).
            x = self._prep(per_layer_patches[:, l])  # [B, K, D]
            xM = x @ M.t()                            # [B, K, C]

            if self.score_mode == "lda":
                # x^T A mu - 0.5 mu^T A mu  (higher = better)
                s = xM - 0.5 * q.view(1, 1, -1)
            else:
                xAx = ((x @ A) * x).sum(dim=-1)       # [B, K]
                s = xAx.unsqueeze(-1) - 2.0 * xM + q.view(1, 1, -1)  # d^2

            # S18: attention-weighted mean over the selected patches
            if patch_weights is not None:
                w = patch_weights[:, l].unsqueeze(-1)        # [B, K, 1]
                s = (s * w).sum(dim=1) / w.sum(dim=1).clamp_min(1e-6)
            else:
                s = s.mean(dim=1)                            # [B, C]

            # S17: attention-mass weighted mean over the layers
            if layer_weights is not None:
                wl = layer_weights[:, l]                     # [B]
            else:
                wl = torch.ones(B, device=device, dtype=torch.float32)
            acc += s * wl.unsqueeze(-1)
            w_sum += wl
            valid = torch.maximum(valid, class_valid.float())

        acc = acc / w_sum.clamp_min(1e-6).unsqueeze(-1)
        if self.score_mode != "lda":
            acc = acc.clamp_min(0.0)
        acc = acc * valid.unsqueeze(0)
        return acc, valid > 0

    @torch.no_grad()
    def compute_logit_biases(
        self,
        attr_patches: torch.Tensor,       # [B, L, K, D]
        obj_patches: torch.Tensor,        # [B, L, K, D]
        all_id_pair: torch.Tensor,        # [n_pairs, 2]
        alpha: float = 1.0,
        attr_layer_weights: Optional[torch.Tensor] = None,
        obj_layer_weights: Optional[torch.Tensor] = None,
        attr_patch_weights: Optional[torch.Tensor] = None,
        obj_patch_weights: Optional[torch.Tensor] = None,
        return_valid: bool = False,
        return_attr_obj: bool = False,
    ) -> torch.Tensor:
        """Additive pair-logit bias built from the per-class bank scores.

        ``score_mode`` decides what is added:

            "loglik"    bias = alpha * zscore(-0.5 * (d2_a + d2_o))
            "lda"       bias = alpha * zscore(      s_a +  s_o )
            "distance"  bias = alpha * zscore(-(d_a + d_o))

        (the sign is folded into ``zscore`` so that larger is always better).
        Classes without samples receive the row mean, i.e. exactly zero after
        z-scoring - not the large positive reward that ``-alpha * d * valid``
        used to hand them.

        When ``return_attr_obj`` is True, per-class attr/obj biases are also
        returned: ``(bias, valid, bias_a, valid_a, bias_o, valid_o)``.
        """
        B = attr_patches.shape[0]
        device = attr_patches.device
        n_pairs = all_id_pair.shape[0]
        n_attrs, n_objs = self.n_attrs, self.n_objs
        zero = torch.zeros(B, n_pairs, device=device, dtype=torch.float32)
        zero_a = torch.zeros(B, n_attrs, device=device, dtype=torch.float32)
        zero_o = torch.zeros(B, n_objs, device=device, dtype=torch.float32)
        zero_a = torch.zeros(B, n_attrs, device=device, dtype=torch.float32)
        zero_o = torch.zeros(B, n_objs, device=device, dtype=torch.float32)
        if not self.built or not self.whiten:
            if return_attr_obj:
                return (zero,
                        torch.zeros(n_pairs, device=device, dtype=torch.bool),
                        zero_a,
                        torch.zeros(n_attrs, device=device, dtype=torch.bool),
                        zero_o,
                        torch.zeros(n_objs, device=device, dtype=torch.bool))
            if return_valid:
                return zero, torch.zeros(
                    n_pairs, device=device, dtype=torch.bool
                )
            return zero

        s_a, valid_a = self._class_scores(
            attr_patches, "attr", attr_layer_weights, attr_patch_weights
        )
        s_o, valid_o = self._class_scores(
            obj_patches, "obj", obj_layer_weights, obj_patch_weights
        )

        aids = all_id_pair[:, 0].to(device=device, dtype=torch.long)
        oids = all_id_pair[:, 1].to(device=device, dtype=torch.long)

        s_pair = s_a[:, aids] + s_o[:, oids]          # [B, P]
        valid = (valid_a[aids] & valid_o[oids])       # [P]

        # Sign: for d / d^2 smaller is better; for the LDA score larger is.
        if self.score_mode == "lda":
            b = s_pair
        elif self.score_mode == "loglik":
            b = -0.5 * s_pair
        else:                                          # "distance"
            b = -torch.sqrt(s_pair.clamp_min(0.0))

        if self.row_zscore:
            b = self._row_zscore(b, valid.to(b.dtype))

        b = b * valid.unsqueeze(0).to(b.dtype)
        b = (float(alpha) * b).to(zero.dtype)

        # --- per-class attr / obj bias (used when added to la / lo) ----
        if return_attr_obj:
            if self.score_mode == "lda":
                b_a, b_o = s_a, s_o
            elif self.score_mode == "loglik":
                b_a, b_o = -0.5 * s_a, -0.5 * s_o
            else:  # "distance"
                b_a = -torch.sqrt(s_a.clamp_min(0.0))
                b_o = -torch.sqrt(s_o.clamp_min(0.0))
            if self.row_zscore:
                b_a = self._row_zscore(b_a, valid_a.to(b_a.dtype))
                b_o = self._row_zscore(b_o, valid_o.to(b_o.dtype))
            b_a = b_a * valid_a.unsqueeze(0).to(b_a.dtype)
            b_o = b_o * valid_o.unsqueeze(0).to(b_o.dtype)
            b_a = (float(alpha) * b_a).to(zero_a.dtype)
            b_o = (float(alpha) * b_o).to(zero_o.dtype)

        if return_attr_obj:
            return b, valid, b_a, valid_a, b_o, valid_o
        if return_valid:
            return b, valid
        return b

    @staticmethod
    def _row_zscore(x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """Centre and scale each row over the observed classes only."""
        denom = valid.sum().clamp_min(1.0)
        mean = (x * valid.unsqueeze(0)).sum(dim=-1, keepdim=True) / denom
        var = (((x - mean) ** 2) * valid.unsqueeze(0)).sum(dim=-1, keepdim=True) / denom
        return (x - mean) / var.clamp_min(0.0).sqrt().clamp_min(1e-6)

    # ------------------------------------------------------------------ #
    # persistence
    # ------------------------------------------------------------------ #
    def state_dict(self) -> dict:
        d = {}
        for l in range(self.n_layers):
            d[f"global_N_{l}"] = self.global_N[l].detach().cpu().clone()
            d[f"global_sum_{l}"] = self.global_sum[l].detach().cpu().clone()
            d[f"global_sum_sq_{l}"] = self.global_sum_sq[l].detach().cpu().clone()
            for key in ("attr", "obj"):
                d[f"class_N_{l}_{key}"] = (
                    self.class_N[l][key].detach().cpu().clone()
                )
                d[f"class_sum_{l}_{key}"] = (
                    self.class_sum[l][key].detach().cpu().clone()
                )
        d["_meta"] = dict(
            dim=self.dim,
            n_layers=self.n_layers,
            n_attrs=self.n_attrs,
            n_objs=self.n_objs,
            epsilon=self.epsilon,
            topk=self.topk,
            l2norm=self.l2norm,
            score_mode=self.score_mode,
            row_zscore=self.row_zscore,
        )
        if self.layer_indices is not None:
            d["_layer_indices"] = torch.tensor(self.layer_indices, dtype=torch.long)
        return d

    def load_state_dict(self, d: dict):
        meta = d.get("_meta")
        if isinstance(meta, dict):
            for key in ("dim", "n_layers", "n_attrs", "n_objs"):
                if int(meta[key]) != int(getattr(self, key)):
                    raise ValueError(
                        f"memory bank mismatch on {key}: "
                        f"checkpoint {meta[key]} vs current {getattr(self, key)}"
                    )
            self.epsilon = float(meta.get("epsilon", self.epsilon))
            self.topk = int(meta.get("topk", self.topk))
            # Statistics are only comparable if they were built in the same
            # feature space / scoring convention.
            self.l2norm = bool(meta.get("l2norm", self.l2norm))
            self.score_mode = str(meta.get("score_mode", self.score_mode))
            self.row_zscore = bool(meta.get("row_zscore", self.row_zscore))

        ckpt_layers = d.get("_layer_indices")
        if ckpt_layers is not None and self.layer_indices is not None:
            ckpt_layers = [int(x) for x in ckpt_layers.tolist()]
            if ckpt_layers != self.layer_indices:
                raise ValueError(
                    "memory bank layer_indices mismatch: "
                    f"checkpoint {ckpt_layers} vs current {self.layer_indices}. "
                    "Bank layer l is positional, so a different list would "
                    "silently misalign the statistics."
                )

        self.device = None
        self._synced = None
        for l in range(self.n_layers):
            self.global_N[l] = d[f"global_N_{l}"].float()
            self.global_sum[l] = d[f"global_sum_{l}"].float()
            self.global_sum_sq[l] = d[f"global_sum_sq_{l}"].float()
            for key in ("attr", "obj"):
                self.class_N[l][key] = d[f"class_N_{l}_{key}"].float()
                self.class_sum[l][key] = d[f"class_sum_{l}_{key}"].float()

        self.cov_inv = {}
        self.whiten = {}
        self.built = True
        self._dirty = True
        self.refresh()

    # ------------------------------------------------------------------ #
    def summary(self) -> str:
        if not self.built:
            return "PatchMemoryBank(separate) — empty (cold start)"
        ready = sum(1 for l in range(self.n_layers) if l in self.whiten)
        n_patches = int(
            sum(float(self.global_N[l].item()) for l in range(self.n_layers))
        )
        n_a = int((self.class_N[0]["attr"] > 0).sum().item()) if self.n_layers else 0
        n_o = int((self.class_N[0]["obj"] > 0).sum().item()) if self.n_layers else 0
        return (
            f"PatchMemoryBank(separate) topk={self.topk} "
            f"eps={self.epsilon} refresh={self.refresh_every} "
            f"l2norm={self.l2norm} score_mode={self.score_mode} "
            f"row_zscore={self.row_zscore}\n"
            f"  patches: {n_patches}  layers ready: {ready}/{self.n_layers}\n"
            f"  attrs: {n_a}/{self.n_attrs}  objs: {n_o}/{self.n_objs}"
        )
