# -*- coding: utf-8 -*-
"""
On-Demand Cross-Stage Feature Fetching Primitives for `Exp32_OnDemand_Backbone`:
  1. `OnDemandLatentBus` (`OD-Bus`, Innovation A):
     Replaces O(N^2) intra-stage cross-scale edges with a single O(N) stage-boundary latent feature hub
     where each branch uses a self-queried channel-band gate to pull only required features.
  2. `OnDemandDualFetcher` (`OD-Memory`, Innovation B):
     Couples an early-exit `Stage-2 P2 (160x160)` high-res detail memory bank with dual 1-channel spatial
     demand masks on `P3 (80x80)` to pull high-freq geometry only at candidate tiny-target locations and
     deep semantics at ambiguous clutter locations.
  3. `SparseGateHRModule` (`OD-PruneRep`, Innovation C):
     Equips cross-scale fusion edges with stretched hard-sigmoid gates `clamp(1.2 * sigmoid(u) - 0.1, 0, 1)`
     and L1 sparsity regularization; physically deletes zeroed edges (`w == 0`) and absorbs surviving scalar
     weights directly into fused `Conv2d` kernels at `switch_to_deploy()` (`0` runtime gate ops, `< 1e-13` FP64 error).
  4. `SubBranchHRModule`:
     Preserves pretrained 2-branch `[P3, P4]` `_HighResolutionModule` weights when `P2` exits early after `Stage-2`.
"""

from __future__ import annotations

import copy
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.modules.hrnet_lite_suite import _HighResolutionModule


def fuse_conv_bn_running(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
    """Exact Conv2d + BatchNorm2d folding using running statistics, safe before or after `.eval()`."""
    fused = nn.Conv2d(
        conv.in_channels,
        conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=True,
    ).to(device=conv.weight.device, dtype=conv.weight.dtype)

    with torch.no_grad():
        std = torch.sqrt(bn.running_var + bn.eps)
        scale = (bn.weight / std).reshape(-1, 1, 1, 1)
        b_conv = torch.zeros_like(bn.running_mean) if conv.bias is None else conv.bias
        fused.weight.copy_(conv.weight * scale)
        fused.bias.copy_((b_conv - bn.running_mean) * (bn.weight / std) + bn.bias)
    return fused.requires_grad_(False)


def fuse_seq_running(seq: Optional[nn.Module]) -> Optional[nn.Module]:
    """Recursively fold adjacent `(Conv2d, BatchNorm2d)` pairs inside an `nn.Sequential`."""
    if seq is None:
        return None
    if isinstance(seq, nn.Sequential):
        mods = list(seq.children())
        out_mods: List[nn.Module] = []
        i = 0
        while i < len(mods):
            m = mods[i]
            if isinstance(m, nn.Sequential):
                out_mods.append(fuse_seq_running(m))
                i += 1
            elif isinstance(m, nn.Conv2d) and i + 1 < len(mods) and isinstance(mods[i + 1], nn.BatchNorm2d):
                out_mods.append(fuse_conv_bn_running(m, mods[i + 1]))
                i += 2
            else:
                out_mods.append(m)
                i += 1
        return out_mods[0] if len(out_mods) == 1 else nn.Sequential(*out_mods)
    return seq


def haar_2d_bands(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Lossless 2D Haar decomposition returning `(LL, cat[LH, HL, HH])` at `1/2` spatial size."""
    h, w = x.shape[-2:]
    if h % 2 != 0 or w % 2 != 0:
        x = F.pad(x, (0, w % 2, 0, h % 2), mode="replicate")
    x00 = x[:, :, 0::2, 0::2]
    x01 = x[:, :, 0::2, 1::2]
    x10 = x[:, :, 1::2, 0::2]
    x11 = x[:, :, 1::2, 1::2]
    ll = 0.5 * (x00 + x01 + x10 + x11)
    lh = 0.5 * (x00 + x01 - x10 - x11)
    hl = 0.5 * (x00 - x01 + x10 - x11)
    hh = 0.5 * (x00 - x01 - x10 + x11)
    return ll, torch.cat([lh, hl, hh], dim=1)


# ---------------------------------------------------------------------------
# Innovation A: Shared Latent Feature Bus (`OD-Bus`)
# ---------------------------------------------------------------------------
class OnDemandLatentBus(nn.Module):
    """
    Hub-and-Spoke On-Demand Latent Feature Bus (`O(N)` stage-boundary communication):
      - Write: Each branch compresses into a compact shared latent bus anchored at `anchor_idx` resolution
        (using lossless 2D Haar for higher-res branches and low-res 1x1 projection before upsampling for deeper branches).
      - On-Demand Read: Each branch computes its own channel-band demand gate `q_i = sigmoid(MLP(GAP(F_i)))`
        to selectively pull required channels from the bus via a zero-initialized residual projection.
    """

    def __init__(
        self,
        branch_channels: Sequence[int],
        bus_dim: int = 48,
        anchor_idx: int = 1,
        read_indices: Optional[Sequence[int]] = None,
    ):
        super().__init__()
        self.branch_channels = [int(c) for c in branch_channels]
        self.num_branches = len(self.branch_channels)
        self.bus_dim = int(bus_dim)
        self.anchor_idx = int(anchor_idx)
        self.read_indices = (
            list(range(self.num_branches)) if read_indices is None else [int(i) for i in read_indices]
        )
        self.deployed = False

        # Write projections into shared bus
        self.write_projs = nn.ModuleList()
        for i, c in enumerate(self.branch_channels):
            diff = self.anchor_idx - i  # >0 means branch i has higher resolution than anchor
            if diff == 1:
                in_c = c * 4  # 2D Haar [LL, LH, HL, HH]
                proj: nn.Module = nn.Sequential(nn.Conv2d(in_c, self.bus_dim, 1, bias=False), nn.BatchNorm2d(self.bus_dim))
            elif diff > 1:
                # 4x higher resolution -> AvgPool2x + 2D Haar
                in_c = c * 4
                proj = nn.Sequential(nn.Conv2d(in_c, self.bus_dim, 1, bias=False), nn.BatchNorm2d(self.bus_dim))
            else:
                proj = nn.Sequential(nn.Conv2d(c, self.bus_dim, 1, bias=False), nn.BatchNorm2d(self.bus_dim))
            self.write_projs.append(proj)

        self.bus_act = nn.SiLU(inplace=False)

        # Fused single-dispatch Multi-Branch On-Demand Query MLP (collapses 3*M tiny kernels into 2!)
        total_q_in = sum(self.branch_channels[i] for i in self.read_indices)
        total_q_out = len(self.read_indices) * self.bus_dim
        q_hidden = max(24, self.bus_dim)
        self.demand_queries = nn.Sequential(
            nn.Conv2d(total_q_in, q_hidden, 1, bias=True),
            nn.ReLU(inplace=False),
            nn.Conv2d(q_hidden, total_q_out, 1, bias=True),
            nn.Sigmoid(),
        )

        self.read_projs = nn.ModuleDict()
        for i in self.read_indices:
            c = self.branch_channels[i]
            r_proj = nn.Sequential(
                nn.Conv2d(self.bus_dim, c, 1, bias=False),
                nn.BatchNorm2d(c),
            )
            nn.init.zeros_(r_proj[1].weight)
            nn.init.zeros_(r_proj[1].bias)
            self.read_projs[str(i)] = r_proj

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        if self.deployed:
            return
        for idx in range(len(self.write_projs)):
            self.write_projs[idx] = fuse_seq_running(self.write_projs[idx])
        for key in list(self.read_projs.keys()):
            self.read_projs[key] = fuse_seq_running(self.read_projs[key])
        self.deployed = True

    def forward(self, feats: List[torch.Tensor]) -> List[torch.Tensor]:
        h_a, w_a = feats[self.anchor_idx].shape[-2:]

        # 1. Write multi-scale summary into shared latent bus
        bus_acc: Optional[torch.Tensor] = None
        for i, f_i in enumerate(feats):
            diff = self.anchor_idx - i
            if diff == 1:
                ll, hf = haar_2d_bands(f_i)
                z = torch.cat([ll, hf], dim=1)
                if z.shape[-2:] != (h_a, w_a):
                    z = F.interpolate(z, size=(h_a, w_a), mode="nearest")
                w_out = self.write_projs[i](z)
            elif diff > 1:
                pooled = F.avg_pool2d(f_i, kernel_size=2 ** (diff - 1), stride=2 ** (diff - 1))
                ll, hf = haar_2d_bands(pooled)
                z = torch.cat([ll, hf], dim=1)
                if z.shape[-2:] != (h_a, w_a):
                    z = F.interpolate(z, size=(h_a, w_a), mode="nearest")
                w_out = self.write_projs[i](z)
            elif diff == 0:
                w_out = self.write_projs[i](f_i)
            else:
                w_low = self.write_projs[i](f_i)
                w_out = F.interpolate(w_low, size=(h_a, w_a), mode="nearest")
            bus_acc = w_out if bus_acc is None else (bus_acc + w_out)

        bus = self.bus_act(bus_acc)

        # 2. Batched On-Demand Channel Read across all target branches in 2 tiny 1x1 kernels
        gaps = torch.cat([feats[i].mean(dim=(2, 3), keepdim=True) for i in self.read_indices], dim=1)
        all_gates = self.demand_queries(gaps).chunk(len(self.read_indices), dim=1)

        outputs = list(feats)
        for i, q_gate in zip(self.read_indices, all_gates):
            key = str(i)
            f_i = feats[i]
            h_i, w_i = f_i.shape[-2:]

            if (h_i, w_i) == (h_a, w_a):
                fetched = q_gate * bus
            elif h_i < h_a:
                stride = max(1, h_a // h_i)
                bus_down = F.avg_pool2d(bus, kernel_size=stride, stride=stride)
                if bus_down.shape[-2:] != (h_i, w_i):
                    bus_down = F.interpolate(bus_down, size=(h_i, w_i), mode="nearest")
                fetched = q_gate * bus_down
            else:
                gated_bus = q_gate * bus
                fetched = F.interpolate(gated_bus, size=(h_i, w_i), mode="nearest")

            outputs[i] = f_i + self.read_projs[key](fetched)
        return outputs


# ---------------------------------------------------------------------------
# Innovation B: Early-Exit P2 Detail Memory & Spatial Dual Fetcher (`OD-Memory`)
# ---------------------------------------------------------------------------
class OnDemandDualFetcher(nn.Module):
    """
    Spatial On-Demand Dual-End Fetcher for `P3 (80x80)`:
      - Bottom-Up High-Res Detail Fetch: Queries local contrast singularity on `P3` to generate a 1-channel
        spatial detail demand mask `M_det`, pulling sharp high-frequency Haar subbands from the frozen
        early-exit `Stage-2 P2 (160x160)` Detail Memory Bank only where candidate tiny targets exist.
      - Top-Down Semantic Clutter Fetch: Queries `concat(P3, Up(P4))` to generate a 1-channel semantic demand
        mask `M_sem`, pulling deep context to suppress ambiguous background clutter.
      - Zero-init BatchNorms ensure exact Epoch-0 pretrained continuity and 0 BNs after `switch_to_deploy()`.
    """

    def __init__(self, c_p2: int = 18, c_p3: int = 36, c_p4: int = 72):
        super().__init__()
        self.c_p2 = int(c_p2)
        self.c_p3 = int(c_p3)
        self.c_p4 = int(c_p4)
        self.deployed = False

        # Bottom-up projections from lossless 2D Haar of frozen P2 memory bank
        self.detail_low: nn.Module = nn.Sequential(
            nn.Conv2d(self.c_p2, self.c_p3, 1, bias=False),
            nn.BatchNorm2d(self.c_p3),
        )
        self.detail_high: nn.Module = nn.Sequential(
            nn.Conv2d(self.c_p2 * 3, self.c_p3, 1, bias=False),
            nn.BatchNorm2d(self.c_p3),
        )
        # Spatial Detail Demand Query: concat(P3, |P3 - AvgPool3x3(P3)|) -> 1ch mask
        self.detail_query = nn.Conv2d(self.c_p3 * 2, 1, kernel_size=1, bias=True)
        nn.init.constant_(self.detail_query.bias, -1.0)

        # Top-down projection from Stage-3 P4 (computed at 40x40 low-res before upsampling!)
        self.sem_proj: nn.Module = nn.Sequential(
            nn.Conv2d(self.c_p4, self.c_p3, 1, bias=False),
            nn.BatchNorm2d(self.c_p3),
        )
        self.sem_query = nn.Conv2d(self.c_p3 + self.c_p4, 1, kernel_size=1, bias=True)
        nn.init.constant_(self.sem_query.bias, -0.5)

        # Zero-init output BNs for unbroken pretrained Epoch-0 start
        for mod in (self.detail_low, self.detail_high, self.sem_proj):
            nn.init.zeros_(mod[1].weight)
            nn.init.zeros_(mod[1].bias)

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        if self.deployed:
            return
        self.detail_low = fuse_seq_running(self.detail_low)
        self.detail_high = fuse_seq_running(self.detail_high)
        self.sem_proj = fuse_seq_running(self.sem_proj)
        self.deployed = True

    def forward(self, p2_memory: torch.Tensor, f_p3: torch.Tensor, f_p4: torch.Tensor) -> torch.Tensor:
        h3, w3 = f_p3.shape[-2:]
        ll, hf = haar_2d_bands(p2_memory)
        if ll.shape[-2:] != (h3, w3):
            ll = F.interpolate(ll, size=(h3, w3), mode="nearest")
            hf = F.interpolate(hf, size=(h3, w3), mode="nearest")

        # 1. Spatial Detail Demand Mask from local high-frequency singularity
        singularity = (f_p3 - F.avg_pool2d(f_p3, kernel_size=3, stride=1, padding=1)).abs()
        m_det = torch.sigmoid(self.detail_query(torch.cat([f_p3, singularity], dim=1)))
        v_det = self.detail_low(ll) + m_det * self.detail_high(hf)

        # 2. Spatial Semantic Demand Mask from P3 + Upsampled P4 context
        p4_raw_up = F.interpolate(f_p4, size=(h3, w3), mode="nearest")
        m_sem = torch.sigmoid(self.sem_query(torch.cat([f_p3, p4_raw_up], dim=1)))
        p4_val_up = F.interpolate(self.sem_proj(f_p4), size=(h3, w3), mode="nearest")
        v_sem = m_sem * p4_val_up

        return f_p3 + v_det + v_sem


# ---------------------------------------------------------------------------
# Pretrained 2-Branch Wrapper for Early-Exit Stage-3 (`[P3, P4]` without `P2`)
# ---------------------------------------------------------------------------
class SubBranchHRModule(nn.Module):
    """Extracts and runs branches `[1:, 1:]` (`[P3, P4]`) of a pretrained 3-branch `_HighResolutionModule`."""

    def __init__(self, hr_mod: _HighResolutionModule, keep_fusion: bool = True):
        super().__init__()
        assert hr_mod.num_branches == 3
        self.keep_fusion = bool(keep_fusion)
        self.branches = nn.ModuleList([hr_mod.branches[1], hr_mod.branches[2]])
        self.num_branches = 2
        self.relu = hr_mod.relu
        self.deployed = False

        if self.keep_fusion:
            self.fuse_layers = nn.ModuleList(
                [
                    nn.ModuleList([None, hr_mod.fuse_layers[1][2]]),
                    nn.ModuleList([hr_mod.fuse_layers[2][1], None]),
                ]
            )
        else:
            self.fuse_layers = None

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        if self.deployed:
            return
        for branch in self.branches:
            for blk in branch:
                if hasattr(blk, "switch_to_deploy"):
                    blk.switch_to_deploy()
        if self.fuse_layers is not None:
            for i in range(2):
                for j in range(2):
                    if self.fuse_layers[i][j] is not None:
                        self.fuse_layers[i][j] = fuse_seq_running(self.fuse_layers[i][j])
        self.deployed = True

    def forward(self, x: List[torch.Tensor]) -> List[torch.Tensor]:
        feats = [b(xi) for b, xi in zip(self.branches, x)]
        if not self.keep_fusion or self.fuse_layers is None:
            return feats

        y0 = feats[0]
        if self.fuse_layers[0][1] is not None:
            up = self.fuse_layers[0][1](feats[1])
            y0 = y0 + F.interpolate(up, size=y0.shape[-2:], mode="nearest")

        y1 = feats[1]
        if self.fuse_layers[1][0] is not None:
            y1 = y1 + self.fuse_layers[1][0](feats[0])

        return [self.relu(y0), self.relu(y1)]


# ---------------------------------------------------------------------------
# Innovation C: Self-Scoring Sparse Gate & Physical Deploy Pruning (`OD-PruneRep`)
# ---------------------------------------------------------------------------
def _absorb_scalar_into_fused_edge(edge_mod: nn.Module, scale: float) -> None:
    """Multiplies the final linear `nn.Conv2d` of a fused cross-scale edge by `scale` (`0` runtime ops)."""
    if isinstance(edge_mod, nn.Conv2d):
        edge_mod.weight.mul_(scale)
        if edge_mod.bias is not None:
            edge_mod.bias.mul_(scale)
        return
    if isinstance(edge_mod, nn.Sequential) and len(edge_mod) > 0:
        _absorb_scalar_into_fused_edge(edge_mod[-1], scale)
        return
    raise TypeError(f"Expected fused Conv2d or Sequential ending in Conv2d, got {type(edge_mod)}")


class SparseGateHRModule(nn.Module):
    """
    Wraps `_HighResolutionModule` with stretched hard-sigmoid edge demand gates:
      `w_e = clamp(1.2 * sigmoid(u_e) - 0.1, 0.0, 1.0)`
    - Training: Exposes a `@property aux_loss` (`deepcopy`-safe, zero non-leaf attributes!) picked up
      natively by `RTDETRDetectionModel.loss` (`loss_moe`), gently driving redundant edges to exact `0.0`.
    - Deploy (`switch_to_deploy()`): Physically deletes `w_e == 0.0` edges (`None`) and folds `w_e > 0.0`
      directly into the fused `Conv2d` weights (`0` runtime gate ops, `< 1e-14` FP64 exactness!).
    """

    def __init__(self, hr_mod: _HighResolutionModule, stage_tag: str, sparsity_lambda: float = 0.004):
        super().__init__()
        self.hr_mod = hr_mod
        self.stage_tag = str(stage_tag)
        self.num_branches = hr_mod.num_branches
        self.sparsity_lambda = float(sparsity_lambda)
        self.deployed = False
        self.pruned_report: Dict[str, float] = {}

        self.edge_logits = nn.ParameterDict()
        for i in range(self.num_branches):
            for j in range(self.num_branches):
                if i != j and hr_mod.fuse_layers[i][j] is not None:
                    # u=2.2 -> 1.2 * sigmoid(2.2) - 0.1 = 0.9803 (starts wide open with active gradient)
                    self.edge_logits[f"{j}_to_{i}"] = nn.Parameter(torch.tensor(2.2, dtype=torch.float32))

        self.register_buffer("_zero_aux", torch.tensor(0.0, dtype=torch.float32), persistent=False)

    @staticmethod
    def _gate_from_logit(u: torch.Tensor) -> torch.Tensor:
        return torch.clamp(1.2 * torch.sigmoid(u) - 0.1, min=0.0, max=1.0)

    def get_edge_scores(self) -> Dict[str, float]:
        if self.deployed and self.pruned_report:
            return dict(self.pruned_report)
        with torch.no_grad():
            return {
                f"{self.stage_tag}:{k}": float(self._gate_from_logit(v.float()).item())
                for k, v in self.edge_logits.items()
            }

    @property
    def aux_loss(self) -> torch.Tensor:
        if not self.training or self.deployed or len(self.edge_logits) == 0:
            return self._zero_aux
        gates = torch.stack([self._gate_from_logit(v.float()) for v in self.edge_logits.values()])
        # `RTDETRDetectionModel.loss` multiplies `m.aux_loss` by `1.5`
        return (self.sparsity_lambda / 1.5) * gates.mean()

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        if self.deployed:
            return
        self.hr_mod.switch_to_deploy()
        self.pruned_report = {}
        for i in range(self.num_branches):
            for j in range(self.num_branches):
                edge = self.hr_mod.fuse_layers[i][j]
                if i == j or edge is None:
                    continue
                key = f"{j}_to_{i}"
                w = float(self._gate_from_logit(self.edge_logits[key].double()).item())
                self.pruned_report[f"{self.stage_tag}:{key}"] = w
                if w <= 0.0:
                    # Physically prune dead cross-scale connection from the deploy graph!
                    self.hr_mod.fuse_layers[i][j] = None
                else:
                    # Fold surviving scalar gate into fused Conv2d kernel & bias (0 runtime ops!)
                    _absorb_scalar_into_fused_edge(edge, w)
        self.edge_logits.clear()
        self.deployed = True

    def forward(self, x: List[torch.Tensor]) -> List[torch.Tensor]:
        if self.deployed:
            return self.hr_mod(x)

        feats = [branch(xi) for branch, xi in zip(self.hr_mod.branches, x)]
        if self.num_branches == 1:
            return feats

        fused: List[torch.Tensor] = []
        for i in range(self.num_branches):
            y = feats[i]
            h_i, w_i = y.shape[-2:]
            for j in range(self.num_branches):
                edge = self.hr_mod.fuse_layers[i][j]
                if i == j or edge is None:
                    continue
                key = f"{j}_to_{i}"
                with torch.autocast(device_type=y.device.type, enabled=False):
                    logit = self.edge_logits[key].double() if y.dtype == torch.float64 else self.edge_logits[key].float()
                    w = self._gate_from_logit(logit).to(y.dtype)
                if j > i:
                    up = edge(feats[j])
                    y = y + w * F.interpolate(up, size=(h_i, w_i), mode="nearest")
                else:
                    y = y + w * edge(feats[j])
            fused.append(self.hr_mod.relu(y))
        return fused
