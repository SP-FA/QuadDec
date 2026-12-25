"""PaDiM-style patch memory bank for CORE (separate attr / obj variant).

For every selected ViT layer the bank keeps per-class Gaussian means and a
patch covariance.  Attribute and object live in two independent banks, and
their per-class scores are added:

    score[pair (a, o)] = score_attr(a) + score_obj(o)
    bias[pair (a, o)]  = alpha * zscore( score[pair] )   (observed classes only)

The bank is built online from the model's own pseudo-labels, so it can only
sharpen decisions the model already makes.

Port of ``feat/memory-bank-separate-core`` onto ``core_scheme3_gqa_twostage``,
then revised (v2) according to the plan in
``docs/memory_bank_branch_analysis.md``:

  S6   Classes are scored with the linear LDA form

         s = x^T A mu - 0.5 mu^T A mu

       (A = covariance inverse).  It puts the bank on a
       log-probability scale, so adding it to ``cos(z, t) / temperature`` is
       a Bayesian fusion of two log-likelihoods instead of adding an
       unbounded, unitless distance.

  S4   Per-row z-scoring over the *observed* classes only.  After z-scoring
       alpha has the meaning "one standard deviation of the bank score", and
       unobserved classes land on the row mean (0) instead of receiving a
       large positive reward, which is what the old ``-alpha * d * valid``
       did (P9).

  S7   Relative ridge: ``cov += epsilon * trace(cov) / D * I``.

  S8   Optional L2 normalisation of patch descriptors on both write and
       query, matching the ``F.normalize`` inside ``vocab_logits``.

  S6   Only the LDA scoring path is kept: it feeds the whitened means
       (``M = mu A``, ``q = diag(mu A mu^T)``) directly, so no full
       ``cov_inv`` matrix needs to be retained at inference time.

  S17  Optional per-layer weights (attention mass of the selected patches).

  S18  Optional per-patch weights (attention score of each selected patch).

  S12  Cross-rank synchronisation of the sufficient statistics, using
       **deltas** so repeated ``all_reduce`` does not double count.

v3 (decoupling + image nuisance removal)
----------------------------------------
The v2 bank stored the *same* raw CLIP descriptor in both banks whenever a
patch was selected by both branches, and measured distances in that raw
space.  Two problems followed: (1) the banks were not decoupled; (2) the
distance was dominated by image-level appearance, because a per-image offset
is shared by every patch and is not removed by a global whitening.

Both fixes live in the *model* (see ``CORE.memory_bank_descriptors``), so the
bank itself only stores what it is given:

  * ``memory_bank_decouple_mode`` projects each patch through the branch's
    own ``linear_b(V_b(x))`` map (the branch evidence space, trained by that
    branch's loss).  The same patch therefore becomes two different vectors.
  * ``memory_bank_image_center`` subtracts the per-image, per-layer mean over
    all patch tokens, so descriptors describe how a patch deviates from its
    own image instead of where the image sits in CLIP space.

This module adds the second half of the metric fix: ``cov_mode="branch"``
estimates one covariance per (bank, layer) instead of pooling attr and obj
descriptors into a single covariance.  With decoupled descriptors the two
spaces are different, so a shared covariance is no longer meaningful.

``feature_mode`` records the descriptor pipeline (e.g. ``"evidence/c"``) and
is persisted with the statistics; loading a checkpoint built in a different
feature space is refused rather than silently mixed.

Layer identity is positional: bank layer ``l`` is the ``l``-th selected ViT
layer in ascending layer order.  ``layer_indices`` is persisted with the bank
and validated on load, because the bank itself cannot tell layers apart.
"""
from typing import Dict, List, Optional

import torch
import torch.distributed as dist


DECOUPLE_MODES = ("none", "value", "evidence")


def feature_mode_from_cfg(cfg) -> str:
    """Descriptor pipeline tag shared by the model and the bank.

    ``"<mode>/<c|n>"``: branch projection mode (``none`` / ``value`` /
    ``evidence``) and whether per-image centering is enabled.
    """
    mode = str(cfg.get("memory_bank_decouple_mode", "evidence"))
    if mode not in DECOUPLE_MODES:
        raise ValueError(
            f"memory_bank_decouple_mode must be one of {DECOUPLE_MODES}, "
            f"got {mode!r}"
        )
    center = bool(cfg.get("memory_bank_image_center", True))
    return f"{mode}/{'c' if center else 'n'}"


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
        row_zscore: bool = True,
        cov_mode: str = "branch",
        feature_mode: str = "none/n",
    ):
        if cov_mode not in ("branch", "shared"):
            raise ValueError(
                f"cov_mode must be 'branch' or 'shared', got {cov_mode!r}"
            )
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
        self.cov_mode = str(cov_mode)
        self.feature_mode = str(feature_mode)
        # "shared" pools both banks' descriptors into one covariance; with
        # decoupled descriptors that is not meaningful, hence per-branch is
        # the default.
        self.gkeys = ("attr", "obj") if self.cov_mode == "branch" else ("shared",)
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

        # Gaussian statistics, one set per covariance key.  ``"shared"`` pools
        # attr+obj descriptors; ``"attr"/"obj"`` keep them apart.
        self.g_N: Dict[str, Dict[int, torch.Tensor]] = {
            k: {l: torch.zeros(()) for l in range(self.n_layers)}
            for k in self.gkeys
        }
        self.g_sum: Dict[str, Dict[int, torch.Tensor]] = {
            k: {l: torch.zeros(self.dim) for l in range(self.n_layers)}
            for k in self.gkeys
        }
        self.g_sum_sq: Dict[str, Dict[int, torch.Tensor]] = {
            k: {l: torch.zeros(self.dim, self.dim) for l in range(self.n_layers)}
            for k in self.gkeys
        }
        # Class-conditional means: always per bank, independent of cov_mode.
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
        # whiten[cov_key][l][bank_key] = (M, q, valid)
        #   M = mu @ A            [C, D]
        #   q = diag(mu A mu^T)   [C]
        #   valid = class has samples
        self.whiten: Dict[str, Dict[int, Dict[str, tuple]]] = {
            k: {} for k in self.gkeys
        }

    def _ensure_device(self, device: torch.device):
        if self.device is not None and self.device == device:
            return
        for k in self.gkeys:
            for l in range(self.n_layers):
                self.g_N[k][l] = self.g_N[k][l].to(device)
                self.g_sum[k][l] = self.g_sum[k][l].to(device)
                self.g_sum_sq[k][l] = self.g_sum_sq[k][l].to(device)
        for l in range(self.n_layers):
            for key in ("attr", "obj"):
                self.class_N[l][key] = self.class_N[l][key].to(device)
                self.class_sum[l][key] = self.class_sum[l][key].to(device)
        self.whiten = {
            k: {
                l: {
                    bk: tuple(t.to(device) for t in entry)
                    for bk, entry in layer_entry.items()
                }
                for l, layer_entry in per_layer.items()
            }
            for k, per_layer in self.whiten.items()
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
        """Detach, cast and optionally L2-normalise patch descriptors.

        Image-level centering and branch decoupling are applied by the model
        *before* the descriptors reach the bank.
        """
        x = x.detach().float()
        if self.l2norm:
            norm = x.norm(dim=-1, keepdim=True)
            x = torch.where(norm > 1e-12, x / norm, torch.zeros_like(x))
        return x

    def _accum_global(self, key: str, l: int, x: torch.Tensor,
                      valid: Optional[torch.Tensor] = None):
        """Accumulate the pooled Gaussian statistics of one (bank, layer)."""
        rows = x.reshape(-1, self.dim)
        if valid is not None:
            rows = rows[valid.reshape(-1)]
        if rows.shape[0] == 0:
            return
        self.g_N[key][l] += rows.shape[0]
        self.g_sum[key][l] += rows.sum(dim=0)
        self.g_sum_sq[key][l] += rows.t() @ rows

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

        ``attr_patches`` / ``obj_patches`` are expected to already live in the
        branch-specific (and image-centered) descriptor space; see
        ``CORE.memory_bank_descriptors``.  ``attr_labels`` / ``obj_labels`` are
        pseudo-labels (the attribute / object head argmax).  The masks
        optionally mark valid patch positions (False = dummy, contributes
        nothing).
        """
        B, L, K, D = attr_patches.shape
        if D != self.dim:
            raise ValueError(
                f"patch dim {D} does not match bank dim {self.dim}"
            )
        if obj_patches.shape != attr_patches.shape:
            raise ValueError(
                "attr_patches and obj_patches must share [B, L, K, D]"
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

            am = a[:, l]  # [B, K, D]
            om = o[:, l]
            av = attr_mask[:, l] if attr_mask is not None else None
            ov = obj_mask[:, l] if obj_mask is not None else None
            if self.cov_mode == "branch":
                self._accum_global("attr", l, am, av)
                self._accum_global("obj", l, om, ov)
            else:
                if av is None and ov is None:
                    merged, merged_v = torch.cat([am, om], dim=1), None
                else:
                    if av is None:
                        av = torch.ones_like(om[..., 0], dtype=torch.bool)
                    if ov is None:
                        ov = torch.ones_like(am[..., 0], dtype=torch.bool)
                    merged = torch.cat([am, om], dim=1)
                    merged_v = torch.cat([av, ov], dim=1)
                self._accum_global("shared", l, merged, merged_v)

        self._n_updates += 1
        self.built = True
        self._dirty = True
        if self._n_updates == 1 or self._n_updates % self.refresh_every == 0:
            self.refresh()

    @torch.no_grad()
    def refresh(self):
        """Rebuild whitened class means (M = mu A, q = mu A mu^T)."""
        if not self._dirty:
            return
        eye = None
        # 一次性读取所有层的样本总数，避免每层一次 host 同步。
        N_list = {wkey: torch.stack([self.g_N[wkey][l] for l in range(self.n_layers)])
                            .to("cpu", torch.float64).tolist()
                  for wkey in self.gkeys}
        for wkey in self.gkeys:
            for l in range(self.n_layers):
                N = float(N_list[wkey][l])
                if N < 2:
                    self.whiten[wkey].pop(l, None)
                    continue

                mu_g = self.g_sum[wkey][l] / N
                cov = (
                    self.g_sum_sq[wkey][l] - N * torch.outer(mu_g, mu_g)
                ) / (N - 1)
                cov = 0.5 * (cov + cov.t())
                if eye is None or eye.shape[0] != cov.shape[0]:
                    eye = torch.eye(
                        cov.shape[0], device=cov.device, dtype=cov.dtype
                    )

                # S7: relative ridge, scaled by the mean prior variance so that
                # epsilon means "this fraction of the average per-dim variance".
                avg_var = cov.diagonal().mean().clamp_min(0.0)
                ridge = self.epsilon * avg_var
                if not torch.isfinite(ridge) or ridge <= 0:
                    ridge = cov.diagonal().mean().clamp_min(1e-6) * 1e-3
                cov = cov + ridge * eye

                # 求逆：优先 Cholesky（速度约为 eigh 的 6 倍，数值上与
                # eigh+特征值下限截断一致，相对误差 ~1e-5）。岭项 ridge>0 已
                # 保证正定；若分解失败（如数值问题/秩亏），回退到特征值下限
                # 截断的伪逆，保持旧行为。
                A = None
                try:
                    Lc = torch.linalg.cholesky(cov)
                    A_try = torch.cholesky_inverse(Lc)
                    if bool(torch.isfinite(A_try).all()):
                        A = A_try
                except RuntimeError:
                    A = None
                if A is None:
                    try:
                        evals, evecs = torch.linalg.eigh(cov)
                        evals = evals.clamp_min(ridge)
                        A = (evecs * evals.reciprocal().unsqueeze(0)) @ evecs.t()
                        if not bool(torch.isfinite(A).all()):
                            A = None
                    except RuntimeError:
                        A = None
                if A is None:
                    self.whiten[wkey].pop(l, None)
                    continue

                entry = {}
                for bank_key in ("attr", "obj"):
                    if wkey != "shared" and wkey != bank_key:
                        continue
                    n = self.class_N[l][bank_key]
                    valid = n > 0
                    mu = self.class_sum[l][bank_key] / n.clamp(min=1.0).unsqueeze(-1)
                    mu = torch.where(valid.unsqueeze(-1), mu, torch.zeros_like(mu))
                    M = mu @ A                       # [C, D]
                    q = (M * mu).sum(dim=-1)         # [C]
                    entry[bank_key] = (M, q, valid)
                self.whiten[wkey][l] = entry

        self._dirty = False

    def _flat_stats(self) -> Dict[str, torch.Tensor]:
        """Flatten every sufficient statistic into a dict of tensors."""
        out = {}
        for k in self.gkeys:
            for l in range(self.n_layers):
                out[f"g_N_{k}_{l}"] = self.g_N[k][l].reshape(1)
                out[f"g_sum_{k}_{l}"] = self.g_sum[k][l]
                out[f"g_sum_sq_{k}_{l}"] = self.g_sum_sq[k][l]
        for l in range(self.n_layers):
            for key in ("attr", "obj"):
                out[f"class_N_{l}_{key}"] = self.class_N[l][key]
                out[f"class_sum_{l}_{key}"] = self.class_sum[l][key]
        return out

    def _load_flat_stats(self, flat: Dict[str, torch.Tensor]):
        for k in self.gkeys:
            for l in range(self.n_layers):
                self.g_N[k][l] = flat[f"g_N_{k}_{l}"].reshape(())
                self.g_sum[k][l] = flat[f"g_sum_{k}_{l}"]
                self.g_sum_sq[k][l] = flat[f"g_sum_sq_{k}_{l}"]
        for l in range(self.n_layers):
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
        keys = list(flat.keys())
        delta_list = [
            (flat[k] if base is None else flat[k] - base[k]).reshape(-1)
            for k in keys
        ]
        # 所有充分统计量拼成一个连续 buffer 做单次 all_reduce，替代逐张量
        # 80 次小 all_reduce（ci 下 2 bank x 8 layer）。
        total_elems = sum(t.numel() for t in delta_list)
        buf = torch.empty(total_elems, dtype=torch.float32,
                          device=delta_list[0].device)
        off = 0
        for t in delta_list:
            buf[off:off + t.numel()].copy_(t)
            off += t.numel()
        dist.all_reduce(buf, op=dist.ReduceOp.SUM)
        off = 0
        for k, t in zip(keys, delta_list):
            cur = buf[off:off + t.numel()].view(flat[k].shape)
            off += t.numel()
            flat[k] = (base[k] + cur) if base is not None else cur.clone()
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
            score: [B, C]  linear LDA score x^T A mu - 0.5 mu^T A mu.
                           Zero for classes without samples.
            valid: [C]     bool, class has at least one sample.
        """
        B = per_layer_patches.shape[0]
        device = per_layer_patches.device
        # A bank restored from a checkpoint (or built on CPU) still holds CPU
        # statistics; migrate them on the first query.  ``update_batch`` does
        # this too, but the query-only path (eval against a loaded bank) never
        # goes through it.
        self._ensure_device(device)
        n_classes = self.n_attrs if bank_key == "attr" else self.n_objs

        wkey = bank_key if self.cov_mode == "branch" else "shared"

        acc = torch.zeros(B, n_classes, device=device, dtype=torch.float32)
        w_sum = torch.zeros(B, device=device, dtype=torch.float32)
        valid = torch.zeros(n_classes, device=device, dtype=torch.float32)

        L = min(per_layer_patches.shape[1], self.n_layers)
        for l in range(L):
            per_layer = self.whiten.get(wkey)
            if not per_layer:
                continue
            entry = per_layer.get(l)
            if entry is None or bank_key not in entry:
                continue
            M, q, class_valid = entry[bank_key]

            # S8: query descriptors must live in the same space as the ones
            # stored by ``update_batch`` (both go through ``_prep``).
            x = self._prep(per_layer_patches[:, l])  # [B, K, D]
            #
            # S6: LDA score  s = x^T A mu - 0.5 mu^T A mu  (higher = better).
            xM = x @ M.t()                            # [B, K, C]
            s = xM - 0.5 * q.view(1, 1, -1)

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

        The LDA score is already "higher = better", so

            bias = alpha * zscore(s_a + s_o)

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

        # LDA scores are higher = better; no sign flip needed.
        b = s_pair

        if self.row_zscore:
            b = self._row_zscore(b, valid.to(b.dtype))

        b = b * valid.unsqueeze(0).to(b.dtype)
        b = (float(alpha) * b).to(zero.dtype)

        # --- per-class attr / obj bias (used when added to la / lo) ----
        if return_attr_obj:
            b_a, b_o = s_a, s_o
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
        for k in self.gkeys:
            for l in range(self.n_layers):
                d[f"g_N_{k}_{l}"] = self.g_N[k][l].detach().cpu().clone()
                d[f"g_sum_{k}_{l}"] = self.g_sum[k][l].detach().cpu().clone()
                d[f"g_sum_sq_{k}_{l}"] = self.g_sum_sq[k][l].detach().cpu().clone()
        for l in range(self.n_layers):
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
            row_zscore=self.row_zscore,
            cov_mode=self.cov_mode,
            feature_mode=self.feature_mode,
        )
        if self.layer_indices is not None:
            d["_layer_indices"] = torch.tensor(self.layer_indices, dtype=torch.long)
        return d

    def load_state_dict(self, d: dict):
        meta = d.get("_meta")
        legacy = "g_N_attr_0" not in d and "g_N_shared_0" not in d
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
            self.row_zscore = bool(meta.get("row_zscore", self.row_zscore))

            ckpt_feature = str(meta.get("feature_mode", "none/n"))
            ckpt_cov = str(meta.get("cov_mode", "shared"))
        else:
            ckpt_feature, ckpt_cov = "none/n", "shared"
        if legacy:
            ckpt_cov = "shared"

        if ckpt_feature != self.feature_mode:
            raise ValueError(
                "memory bank feature space mismatch: checkpoint was built with "
                f"feature_mode={ckpt_feature!r}, current run uses "
                f"{self.feature_mode!r}.  The sufficient statistics are only "
                "valid in the descriptor space they were accumulated in; "
                "rebuild the bank instead of loading it."
            )
        if ckpt_cov != self.cov_mode:
            raise ValueError(
                "memory bank covariance mode mismatch: checkpoint "
                f"cov_mode={ckpt_cov!r}, current run uses {self.cov_mode!r}.  "
                "Set memory_bank_cov to match the checkpoint or rebuild."
            )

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
        if legacy:
            # v2 checkpoint: one pooled covariance shared by both banks, stored
            # under the old ``global_*_[l]`` keys.  Only valid in raw feature
            # space with shared covariance (both checked above).
            for l in range(self.n_layers):
                self.g_N["shared"][l] = d[f"global_N_{l}"].float()
                self.g_sum["shared"][l] = d[f"global_sum_{l}"].float()
                self.g_sum_sq["shared"][l] = d[f"global_sum_sq_{l}"].float()
        else:
            for k in self.gkeys:
                for l in range(self.n_layers):
                    self.g_N[k][l] = d[f"g_N_{k}_{l}"].float()
                    self.g_sum[k][l] = d[f"g_sum_{k}_{l}"].float()
                    self.g_sum_sq[k][l] = d[f"g_sum_sq_{k}_{l}"].float()
        for l in range(self.n_layers):
            for key in ("attr", "obj"):
                self.class_N[l][key] = d[f"class_N_{l}_{key}"].float()
                self.class_sum[l][key] = d[f"class_sum_{l}_{key}"].float()

        self.whiten = {k: {} for k in self.gkeys}
        self.built = True
        self._dirty = True
        self.refresh()

    # ------------------------------------------------------------------ #
    def summary(self) -> str:
        if not self.built:
            return "PatchMemoryBank(separate) — empty (cold start)"
        ready = {
            k: sum(1 for l in range(self.n_layers) if l in self.whiten.get(k, {}))
            for k in self.gkeys
        }
        n_patches = {
            k: int(sum(float(self.g_N[k][l].item()) for l in range(self.n_layers)))
            for k in self.gkeys
        }
        n_a = int((self.class_N[0]["attr"] > 0).sum().item()) if self.n_layers else 0
        n_o = int((self.class_N[0]["obj"] > 0).sum().item()) if self.n_layers else 0
        ready_s = ", ".join(f"{k} {ready[k]}/{self.n_layers}" for k in self.gkeys)
        patch_s = ", ".join(f"{k} {n_patches[k]}" for k in self.gkeys)
        return (
            f"PatchMemoryBank(separate) topk={self.topk} "
            f"eps={self.epsilon} refresh={self.refresh_every} "
            f"l2norm={self.l2norm} row_zscore={self.row_zscore}\n"
            f"  cov={self.cov_mode} feature={self.feature_mode}\n"
            f"  patches: {patch_s}\n"
            f"  layers ready: {ready_s}\n"
            f"  attrs: {n_a}/{self.n_attrs}  objs: {n_o}/{self.n_objs}"
        )
