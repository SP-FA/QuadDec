"""PaDiM-style patch memory bank for CORE (separate attr / obj variant).

For every selected ViT layer the bank keeps one **shared** covariance of patch
descriptors plus per-class Gaussian means.  Attribute and object live in two
independent banks, and their Mahalanobis distances are added:

    bias[pair (a, o)] = -alpha * ( d_attr(a) + d_obj(o) )

The bank is built online from the model's own pseudo-labels (the *unbiased*
argmax), so it can only sharpen decisions the model already makes.

Port of ``feat/memory-bank-separate-core`` onto ``core_scheme3_gqa_twostage``
with the corrections documented in ``docs/memory_bank_branch_analysis.md`` §8.1:

  A. Classes with no sample yet get **zero bias**.  The original filled their
     distance with 0, which after ``-alpha * d`` silently *raised* them above
     every observed class.
  B. The bias of a batch is computed **before** that batch is accumulated into
     the bank, so a sample never votes for its own pseudo-label.
  C. Optional cross-rank synchronisation of the sufficient statistics.
  D. Vectorised class means and the Gram identity

         (x - m)^T A (x - m) = x^T A x - 2 x^T A m + m^T A m

     so no ``[B, C, K, D]`` tensor is ever materialised.

Layer identity is positional: bank layer ``l`` is the ``l``-th selected ViT
layer in ascending layer order.  ``layer_indices`` is persisted with the bank
and validated on load, because the bank itself cannot tell layers apart.
"""
from typing import Dict, List, Optional

import torch
import torch.distributed as dist


class PatchMemoryBank:
    """Per-layer Gaussian bank over patch descriptors (attribute + object)."""

    def __init__(
        self,
        dim: int,
        n_layers: int,
        n_attrs: int,
        n_objs: int,
        epsilon: float = 0.01,
        topk: int = 10,
        layer_indices: Optional[List[int]] = None,
        refresh_every: int = 1,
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
        self.device = device

    # ------------------------------------------------------------------ #
    # accumulation
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def update_batch(
        self,
        attr_patches: torch.Tensor,   # [B, L, K, D]
        obj_patches: torch.Tensor,    # [B, L, K, D]
        attr_labels: torch.Tensor,    # [B]
        obj_labels: torch.Tensor,     # [B]
    ):
        """Accumulate one batch of selected patches.

        ``attr_labels`` / ``obj_labels`` are pseudo-labels (the model's own
        unbiased argmax mapped back through ``all_id_pair``).
        """
        B, L, K, D = attr_patches.shape
        if D != self.dim:
            raise ValueError(
                f"patch dim {D} does not match bank dim {self.dim}"
            )
        device = attr_patches.device
        self._ensure_device(device)

        a = attr_patches.detach().float()
        o = obj_patches.detach().float()
        aid = attr_labels.to(device=device, dtype=torch.long)
        oid = obj_labels.to(device=device, dtype=torch.long)

        a_sum = a.sum(dim=2)  # [B, L, D]
        o_sum = o.sum(dim=2)  # [B, L, D]
        per_sample = a.new_full((B,), float(K))

        for l in range(min(L, self.n_layers)):
            self.class_sum[l]["attr"].index_add_(0, aid, a_sum[:, l])
            self.class_N[l]["attr"].index_add_(0, aid, per_sample)
            self.class_sum[l]["obj"].index_add_(0, oid, o_sum[:, l])
            self.class_N[l]["obj"].index_add_(0, oid, per_sample)

            all_p = torch.cat(
                [a[:, l].reshape(-1, D), o[:, l].reshape(-1, D)], dim=0
            )  # [2*B*K, D]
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
            cov = cov + self.epsilon * eye

            try:
                A = torch.linalg.inv(cov)
            except RuntimeError:
                A = torch.linalg.inv(cov + 10.0 * self.epsilon * eye)
            self.cov_inv[l] = A

            entry = {}
            for key, n_classes in (("attr", self.n_attrs), ("obj", self.n_objs)):
                n = self.class_N[l][key]
                valid = n > 0
                mu = self.class_sum[l][key] / n.clamp(min=1.0).unsqueeze(-1)
                mu = torch.where(valid.unsqueeze(-1), mu, torch.zeros_like(mu))
                M = mu @ A                       # [C, D]
                q = (M * mu).sum(dim=-1)         # [C]
                entry[key] = (M, q, valid)
            self.whiten[l] = entry

        self._dirty = False

    @torch.no_grad()
    def sync_stats(self):
        """All-reduce the sufficient statistics across ranks (optional)."""
        if not (dist.is_available() and dist.is_initialized()):
            return
        if dist.get_world_size() <= 1:
            return
        for l in range(self.n_layers):
            tensors = [
                self.global_N[l].reshape(1),
                self.global_sum[l],
                self.global_sum_sq[l],
                self.class_N[l]["attr"],
                self.class_sum[l]["attr"],
                self.class_N[l]["obj"],
                self.class_sum[l]["obj"],
            ]
            for t in tensors:
                dist.all_reduce(t, op=dist.ReduceOp.SUM)
        self._dirty = True
        self.refresh()

    # ------------------------------------------------------------------ #
    # inference
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def _mahalanobis(
        self, per_layer_patches: torch.Tensor, bank_key: str
    ) -> tuple:
        """Mean Mahalanobis distance over layers.

        Returns:
            d:     [B, C]  distance (0 for classes without samples)
            valid: [C]     bool, class has at least one sample
        """
        B = per_layer_patches.shape[0]
        device = per_layer_patches.device
        n_classes = self.n_attrs if bank_key == "attr" else self.n_objs

        d2_sum = torch.zeros(B, n_classes, device=device, dtype=torch.float32)
        n_valid = torch.zeros(n_classes, device=device, dtype=torch.float32)
        L = min(per_layer_patches.shape[1], self.n_layers)

        for l in range(L):
            entry = self.whiten.get(l)
            A = self.cov_inv.get(l)
            if entry is None or A is None or bank_key not in entry:
                continue
            M, q, valid = entry[bank_key]

            x = per_layer_patches[:, l].float()      # [B, K, D]
            xA = x @ A                                # [B, K, D]
            xAx = (xA * x).sum(dim=-1)                # [B, K]
            xM = x @ M.t()                            # [B, K, C]
            d2_l = (xAx.unsqueeze(-1) - 2.0 * xM + q).mean(dim=1)  # [B, C]

            d2_sum += d2_l * valid
            n_valid += valid.float()

        d2 = d2_sum / n_valid.clamp(min=1.0)
        valid = n_valid > 0
        d = torch.sqrt(d2.clamp(min=0.0))
        return d, valid

    @torch.no_grad()
    def compute_logit_biases(
        self,
        attr_patches: torch.Tensor,       # [B, L, K, D]
        obj_patches: torch.Tensor,        # [B, L, K, D]
        all_id_pair: torch.Tensor,        # [n_pairs, 2]
        alpha: float = 1.0,
    ) -> torch.Tensor:
        """Additive pair-logit bias ``-alpha * (d_attr[a] + d_obj[o])``.

        Classes without samples receive exactly **zero** bias.
        """
        B = attr_patches.shape[0]
        device = attr_patches.device
        n_pairs = all_id_pair.shape[0]
        if not self.built or not self.whiten:
            return torch.zeros(B, n_pairs, device=device, dtype=torch.float32)

        d_a, valid_a = self._mahalanobis(attr_patches, "attr")
        d_o, valid_o = self._mahalanobis(obj_patches, "obj")

        aids = all_id_pair[:, 0].to(device=device, dtype=torch.long)
        oids = all_id_pair[:, 1].to(device=device, dtype=torch.long)

        d_pair = d_a[:, aids] + d_o[:, oids]
        valid = valid_a[aids] & valid_o[oids]
        return -float(alpha) * d_pair * valid.unsqueeze(0).to(d_pair.dtype)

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
            f"eps={self.epsilon} refresh={self.refresh_every}\n"
            f"  patches: {n_patches}  layers ready: {ready}/{self.n_layers}\n"
            f"  attrs: {n_a}/{self.n_attrs}  objs: {n_o}/{self.n_objs}"
        )
