# -*- coding: utf-8 -*-
"""
AutoPath-L2 V3: Information-Demand-Driven Adaptive Topology Learning Backbones
==============================================================================
Shifts the core paradigm from "what can be pruned" to "which computations generate
effective task information for tiny UAVs at minimal end-to-end latency":

  1. Information-Value Driven Node-Path Synergy:
     - Tracks training-only EMA node innovation `v_node = ||B(x) - x|| / (||x|| + eps)`
       and cross-scale path non-redundancy `v_path = 1 - cos_sim(op(f_j), f_i)`.
     - Computes information-weighted branch supply `I_j` and couples path retention to
       both source branch information supply AND path novelty (0.00 ms deploy overhead).
  2. Target-Aware High-Res Detail Fidelity (GT-Box Foreground vs. Background SCR):
     - Uses GT UAV boxes during training to build a dilated foreground mask `M_fg` and
       background mask `M_bg` on `P3 (80x80)`.
     - Preserves Stage2-P2 -> Stage4-P3 high-frequency detail strictly on UAV targets
       while suppressing invalid high-frequency background clutter (0.00 ms deploy overhead).
  3. End-to-End Marginal GPU Latency LUT:
     - Measures real marginal FP16 latency `T(stage_full) - T(stage_without_archetype)`
       inside the actual fused stage on the target GPU, capturing memory traffic and
       kernel launch efficiency rather than naive isolated-op summation.
  4. Adaptive Convergence-Triggered Freeze + Train/EMA/Deploy Topology Consistency:
     - Monitors sliding-window gate flip rate, achieved marginal latency ratio, and
       validation mAP stability to adaptively freeze topology (with safe bounds),
       synchronizes binary masks directly to `trainer.ema.ema`, and saves `best_frozen.pt`.
"""
from __future__ import annotations

import copy
import math
import statistics
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.modules.exp28_plus import HRNetRepStarFast
from ultralytics.nn.modules.hrnet_lite_suite import (
    BaseHRNetV2W18,
    _HighResolutionModule,
    fuse_sequential_conv_bn,
)


def annealed_ste_gate(
    logit: torch.Tensor,
    tau: float = 1.0,
    frozen_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if frozen_mask is not None:
        m = frozen_mask.to(device=logit.device, dtype=torch.float32)
        return m, m
    p = torch.sigmoid(logit.float() / max(float(tau), 1e-3))
    g_hard = (p >= 0.5).to(p.dtype)
    g_ste = g_hard + (p - p.detach())
    return g_ste, p


def _deploy_copy(mod: nn.Module) -> nn.Module:
    m = copy.deepcopy(mod).eval()
    if hasattr(m, "switch_to_deploy") and callable(m.switch_to_deploy):
        m.switch_to_deploy()
    else:
        for sub in m.modules():
            if sub is not m and hasattr(sub, "switch_to_deploy") and callable(sub.switch_to_deploy):
                sub.switch_to_deploy()
    return m


def _fallback_cost(mod: nn.Module, c_in: int, hw_in: Tuple[int, int]) -> float:
    h, w = int(hw_in[0]), int(hw_in[1])
    macs, cur_h, cur_w = 0.0, h, w
    for m in mod.modules():
        if isinstance(m, nn.Conv2d):
            kh, kw = m.kernel_size if isinstance(m.kernel_size, tuple) else (m.kernel_size, m.kernel_size)
            sh, sw = m.stride if isinstance(m.stride, tuple) else (m.stride, m.stride)
            cur_h, cur_w = max(1, cur_h // sh), max(1, cur_w // sw)
            macs += cur_h * cur_w * m.out_channels * (m.in_channels / max(1, m.groups)) * kh * kw
    return float(max(macs + 4.0 * h * w * c_in * 10.0, 1.0))


class AutoNodeBlockV3(nn.Module):
    """Information-aware STE node gate tracking empirical residual innovation EMA."""

    def __init__(
        self,
        block: nn.Module,
        channels: int,
        hw: Tuple[int, int],
        tag: str,
        *,
        is_anchor: bool = False,
        init_logit: float = 1.0,
    ):
        super().__init__()
        self.block = block
        self.channels = int(channels)
        self.hw = (int(hw[0]), int(hw[1]))
        self.tag = str(tag)
        self.is_anchor = bool(is_anchor)
        self.tau = 1.5
        self.warmup_lock = True

        dep_blk = _deploy_copy(block)
        raw_cost = _fallback_cost(dep_blk, self.channels, self.hw)
        self.register_buffer("cost", torch.tensor(raw_cost, dtype=torch.float32))
        self.register_buffer("info_ema", torch.tensor(0.5, dtype=torch.float32))
        # int8 so Ultralytics ModelEMA (is_floating_point) never corrupts frozen masks
        self.register_buffer("frozen_mask", torch.tensor(-1, dtype=torch.int8))

        self.logit: Optional[nn.Parameter] = None if self.is_anchor else nn.Parameter(
            torch.tensor(float(init_logit), dtype=torch.float32)
        )

    def _get_frozen(self) -> Optional[torch.Tensor]:
        return self.frozen_mask.to(dtype=torch.float32) if int(self.frozen_mask.item()) >= 0 else None

    def gate_ste_and_prob(self) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.is_anchor or self.logit is None:
            one = torch.ones((), device=self.cost.device, dtype=torch.float32)
            return one, one
        fm = self._get_frozen()
        if fm is not None:
            return fm, fm
        if self.warmup_lock:
            one = torch.ones((), device=self.cost.device, dtype=torch.float32)
            return one, one
        return annealed_ste_gate(self.logit, tau=self.tau, frozen_mask=None)

    @torch.no_grad()
    def is_active(self) -> bool:
        if self.is_anchor or self.logit is None:
            return True
        fm = self._get_frozen()
        if fm is not None:
            return bool(fm.item() >= 0.5)
        return bool(torch.sigmoid(self.logit.float() / max(self.tau, 1e-3)).item() >= 0.5)

    @torch.no_grad()
    def freeze_gate(self, forced_val: Optional[float] = None) -> None:
        if self.is_anchor or self.logit is None:
            self.frozen_mask.fill_(1)
            return
        val = (1 if self.is_active() else 0) if forced_val is None else (1 if float(forced_val) >= 0.5 else 0)
        self.frozen_mask.fill_(val)
        self.logit.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.is_anchor or self.logit is None:
            y = self.block(x)
            if self.training:
                with torch.no_grad():
                    innov = (y.float() - x.float()).norm() / (x.float().norm().clamp_min(1e-5))
                    self.info_ema.mul_(0.95).add_(0.05 * innov.clamp(0.0, 2.0))
            return y
        fm_i = int(self.frozen_mask.item())
        if fm_i == 0:
            return x
        if fm_i == 1:
            return self.block(x)
        if self.warmup_lock:
            y = self.block(x)
            if self.training:
                with torch.no_grad():
                    innov = (y.float() - x.float()).norm() / (x.float().norm().clamp_min(1e-5))
                    self.info_ema.mul_(0.95).add_(0.05 * innov.clamp(0.0, 2.0))
            return y

        g_ste, _ = self.gate_ste_and_prob()
        if not self.training and g_ste.item() < 0.5:
            return x
        y = self.block(x)
        if self.training:
            with torch.no_grad():
                innov = (y.float() - x.float()).norm() / (x.float().norm().clamp_min(1e-5))
                self.info_ema.mul_(0.95).add_(0.05 * innov.clamp(0.0, 2.0))
        return x + g_ste.to(dtype=x.dtype) * (y - x)


class AutoPathHRModuleV3(nn.Module):
    """Information-value coupled HR module with novelty-weighted path synergy & zero-overhead deploy."""

    def __init__(
        self,
        hr_mod: _HighResolutionModule,
        channels: Sequence[int],
        grid_hw: Sequence[Tuple[int, int]],
        stage_tag: str,
        *,
        init_logit: float = 1.0,
    ):
        super().__init__()
        self.num_branches = int(hr_mod.num_branches)
        self.channels = tuple(int(c) for c in channels)
        self.grid_hw = tuple((int(h), int(w)) for h, w in grid_hw)
        self.stage_tag = str(stage_tag)
        self.deployed = False
        self.tau = 1.5
        self.warmup_lock = True
        self.relu = nn.ReLU(inplace=True)

        wrapped_branches = []
        for b_idx, br in enumerate(hr_mod.branches):
            c_b, hw_b = self.channels[b_idx], self.grid_hw[b_idx]
            n_blk = len(br)
            new_blks = [
                AutoNodeBlockV3(
                    blk,
                    channels=c_b,
                    hw=hw_b,
                    tag=f"{stage_tag}.b{b_idx}.k{k_idx}",
                    is_anchor=(k_idx == n_blk - 1),
                    init_logit=init_logit,
                )
                for k_idx, blk in enumerate(br)
            ]
            wrapped_branches.append(nn.Sequential(*new_blks))
        self.branches = nn.ModuleList(wrapped_branches)

        self.fuse_layers = hr_mod.fuse_layers
        edges: List[Tuple[int, int]] = []
        edge_costs: List[float] = []
        if self.num_branches > 1:
            for i in range(self.num_branches):
                for j in range(self.num_branches):
                    op = self.fuse_layers[i][j]
                    if i != j and op is not None:
                        edges.append((i, j))
                        dep_op = fuse_sequential_conv_bn(copy.deepcopy(op).eval())
                        edge_costs.append(_fallback_cost(dep_op, self.channels[j], self.grid_hw[j]))

        self.edges: Tuple[Tuple[int, int], ...] = tuple(edges)
        if edges:
            self.edge_logits: Optional[nn.Parameter] = nn.Parameter(
                torch.full((len(edges),), float(init_logit), dtype=torch.float32)
            )
            self.register_buffer("edge_costs", torch.tensor(edge_costs, dtype=torch.float32))
            self.register_buffer("edge_novelty_ema", torch.full((len(edges),), 0.5, dtype=torch.float32))
            self.register_buffer("edge_frozen_mask", torch.full((len(edges),), -1, dtype=torch.int8))
        else:
            self.edge_logits = None
            self.register_buffer("edge_costs", torch.zeros(0, dtype=torch.float32))
            self.register_buffer("edge_novelty_ema", torch.zeros(0, dtype=torch.float32))
            self.register_buffer("edge_frozen_mask", torch.zeros(0, dtype=torch.int8))

        self._deploy_edges: Tuple[Tuple[int, int, bool], ...] = ()
        self._pruned_summary: Dict[str, object] = {}

    def _edge_frozen(self) -> Optional[torch.Tensor]:
        return self.edge_frozen_mask.to(dtype=torch.float32) if (len(self.edges) > 0 and int(self.edge_frozen_mask[0].item()) >= 0) else None

    def edge_gates_ste_and_prob(self) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        if self.edge_logits is None or len(self.edges) == 0:
            return None, None
        fm = self._edge_frozen()
        if fm is not None:
            return fm, fm
        if self.warmup_lock:
            ones = torch.ones_like(self.edge_logits, dtype=torch.float32)
            return ones, ones
        return annealed_ste_gate(self.edge_logits, tau=self.tau, frozen_mask=None)

    def branch_info_supply(self) -> List[torch.Tensor]:
        """Information-weighted vitality `I_b in [0, 1]` of each branch based on residual innovation EMA."""
        supplies = []
        for br in self.branches:
            num_terms, den_val = [], 0.0
            for blk in br:
                if isinstance(blk, AutoNodeBlockV3):
                    w_info = float(blk.info_ema.item()) + 0.05
                    g_ste, _ = blk.gate_ste_and_prob()
                    num_terms.append(g_ste * w_info)
                    den_val += w_info
            if num_terms and den_val > 0.0:
                supplies.append(torch.stack(num_terms).sum() / den_val)
            else:
                supplies.append(torch.ones((), device=self.edge_costs.device, dtype=torch.float32))
        return supplies

    def info_synergy_loss(self) -> Optional[torch.Tensor]:
        """Information-Demand Synergy:
        Penalizes keeping a path `j -> i` when source branch `j` supplies low information `(1 - I_j)`
        OR when the path carries redundant information `(1 - novelty_ema)`.
        """
        g_edge, _ = self.edge_gates_ste_and_prob()
        if g_edge is None or self.warmup_lock or self._edge_frozen() is not None:
            return None
        supplies = self.branch_info_supply()
        terms = []
        for idx, (i, j) in enumerate(self.edges):
            redundancy = (1.0 - self.edge_novelty_ema[idx].clamp(0.0, 1.0)).detach()
            low_supply = 1.0 - supplies[j]
            terms.append(g_edge[idx] * (0.6 * low_supply + 0.4 * redundancy))
        return torch.stack(terms).mean() if terms else None

    @torch.no_grad()
    def freeze_topology(self, forced_edge_mask: Optional[torch.Tensor] = None) -> None:
        for br in self.branches:
            for blk in br:
                if isinstance(blk, AutoNodeBlockV3):
                    blk.freeze_gate()
        if self.edge_logits is not None and len(self.edges) > 0:
            if forced_edge_mask is not None:
                active = (forced_edge_mask.to(device=self.edge_frozen_mask.device) >= 0.5).to(torch.int8)
            else:
                active = (torch.sigmoid(self.edge_logits.float() / max(self.tau, 1e-3)) >= 0.5).to(torch.int8)
            self.edge_frozen_mask.copy_(active)
            self.edge_logits.requires_grad_(False)

    def switch_to_deploy(self) -> None:
        if self.deployed:
            return
        self.eval()

        kept_nodes, dropped_nodes = [], []
        for b_idx in range(len(self.branches)):
            live_blocks: List[nn.Module] = []
            for blk in self.branches[b_idx]:
                if isinstance(blk, AutoNodeBlockV3):
                    if blk.is_active():
                        raw = blk.block
                        if hasattr(raw, "switch_to_deploy") and callable(raw.switch_to_deploy):
                            raw.switch_to_deploy()
                        live_blocks.append(raw)
                        kept_nodes.append(blk.tag)
                    else:
                        dropped_nodes.append(blk.tag)
                else:
                    if hasattr(blk, "switch_to_deploy") and callable(blk.switch_to_deploy):
                        blk.switch_to_deploy()
                    live_blocks.append(blk)
            self.branches[b_idx] = nn.Sequential(*live_blocks)

        kept_edges, dropped_edges, deploy_edges = [], [], []
        if self.edge_logits is not None and len(self.edges) > 0:
            with torch.no_grad():
                fm = self._edge_frozen()
                if fm is not None:
                    active_mask = (fm >= 0.5).cpu().tolist()
                else:
                    active_mask = (torch.sigmoid(self.edge_logits.float() / max(self.tau, 1e-3)) >= 0.5).cpu().tolist()
            for (i, j), keep in zip(self.edges, active_mask):
                if keep and self.fuse_layers[i][j] is not None:
                    self.fuse_layers[i][j] = fuse_sequential_conv_bn(self.fuse_layers[i][j])
                    kept_edges.append((i, j))
                    deploy_edges.append((i, j, j > i))
                else:
                    self.fuse_layers[i][j] = None
                    dropped_edges.append((i, j))
            self.edge_logits = None

        self._deploy_edges = tuple(deploy_edges)
        self._pruned_summary = {
            "kept_nodes": kept_nodes,
            "dropped_nodes": dropped_nodes,
            "kept_edges": kept_edges,
            "dropped_edges": dropped_edges,
        }
        self.deployed = True

    def forward(self, x: List[torch.Tensor]) -> List[torch.Tensor]:
        feats = [br(xi) if len(br) > 0 else xi for br, xi in zip(self.branches, x)]
        if self.num_branches == 1:
            return feats

        if self.deployed:
            if not self._deploy_edges:
                return feats
            outs = list(feats)
            touched = [False] * self.num_branches
            for i, j, is_up in self._deploy_edges:
                op = self.fuse_layers[i][j]
                z = op(feats[j])
                if is_up:
                    z = F.interpolate(z, size=feats[i].shape[-2:], mode="nearest")
                outs[i] = outs[i] + z
                touched[i] = True
            for i in range(self.num_branches):
                if touched[i]:
                    outs[i] = self.relu(outs[i])
            return outs

        g_ste, _ = self.edge_gates_ste_and_prob()
        if g_ste is None:
            return feats
        fm = self._edge_frozen()
        outs = list(feats)
        touched = [False] * self.num_branches
        for idx, (i, j) in enumerate(self.edges):
            op = self.fuse_layers[i][j]
            if op is None:
                continue
            if (not self.training or fm is not None) and g_ste[idx].item() < 0.5:
                continue
            z = op(feats[j])
            if j > i:
                z = F.interpolate(z, size=feats[i].shape[-2:], mode="nearest")
            if self.training and fm is None:
                with torch.no_grad():
                    zf = z.float().flatten(1)
                    ff = feats[i].float().flatten(1)
                    cos = F.cosine_similarity(zf, ff, dim=1).clamp(-1.0, 1.0).mean()
                    novelty = (1.0 - cos.abs()).clamp(0.0, 1.0)
                    self.edge_novelty_ema[idx].mul_(0.95).add_(0.05 * novelty)
            outs[i] = outs[i] + g_ste[idx].to(dtype=z.dtype) * z
            touched[i] = True
        for i in range(self.num_branches):
            if touched[i]:
                outs[i] = F.relu(outs[i], inplace=False)
        return outs


def _wrap_hrnet_v3(
    backbone: BaseHRNetV2W18,
    *,
    target_cost_ratio: float = 0.65,
    lambda_target: float = 0.45,
    lambda_l1: float = 0.02,
    lambda_synergy: float = 0.06,
    lambda_target_scr: float = 0.03,
    init_logit: float = 1.0,
) -> None:
    backbone.autopath_v3 = True
    backbone.autopath_target_ratio = float(target_cost_ratio)
    backbone.autopath_lambda_target = float(lambda_target)
    backbone.autopath_lambda_l1 = float(lambda_l1)
    backbone.autopath_lambda_synergy = float(lambda_synergy)
    backbone.autopath_lambda_target_scr = float(lambda_target_scr)
    backbone.autopath_deployed = False
    backbone.autopath_frozen = False
    backbone._cached_p2_s2: Optional[torch.Tensor] = None
    backbone._cached_p3_out: Optional[torch.Tensor] = None

    if len(backbone.layer1) > 1:
        new_l1: List[nn.Module] = [backbone.layer1[0]]
        for k in range(1, len(backbone.layer1)):
            new_l1.append(
                AutoNodeBlockV3(
                    backbone.layer1[k],
                    channels=256,
                    hw=(160, 160),
                    tag=f"layer1.k{k}",
                    is_anchor=(k == 1),
                    init_logit=init_logit,
                )
            )
        backbone.layer1 = nn.Sequential(*new_l1)

    backbone.stage2 = nn.Sequential(*[
        AutoPathHRModuleV3(m, (18, 36), ((160, 160), (80, 80)), f"stage2.m{idx}", init_logit=init_logit)
        if isinstance(m, _HighResolutionModule) else m
        for idx, m in enumerate(backbone.stage2)
    ])
    backbone.stage3 = nn.Sequential(*[
        AutoPathHRModuleV3(m, (18, 36, 72), ((160, 160), (80, 80), (40, 40)), f"stage3.m{idx}", init_logit=init_logit)
        if isinstance(m, _HighResolutionModule) else m
        for idx, m in enumerate(backbone.stage3)
    ])
    if backbone.prune_stage4_p2:
        s4_ch, s4_hw = (36, 72, 144), ((80, 80), (40, 40), (20, 20))
    else:
        s4_ch, s4_hw = (18, 36, 72, 144), ((160, 160), (80, 80), (40, 40), (20, 20))
    backbone.stage4 = nn.Sequential(*[
        AutoPathHRModuleV3(m, s4_ch, s4_hw, f"stage4.m{idx}", init_logit=init_logit)
        if isinstance(m, _HighResolutionModule) else m
        for idx, m in enumerate(backbone.stage4)
    ])


def _deploy_layer1_v3(backbone: BaseHRNetV2W18) -> Tuple[List[str], List[str]]:
    kept, dropped, live_l1 = [], [], []
    for blk in backbone.layer1:
        if isinstance(blk, AutoNodeBlockV3):
            if blk.is_active():
                raw = blk.block
                if hasattr(raw, "switch_to_deploy") and callable(raw.switch_to_deploy):
                    raw.switch_to_deploy()
                live_l1.append(raw)
                kept.append(blk.tag)
            else:
                dropped.append(blk.tag)
        else:
            if hasattr(blk, "switch_to_deploy") and callable(blk.switch_to_deploy):
                blk.switch_to_deploy()
            live_l1.append(blk)
    backbone.layer1 = nn.Sequential(*live_l1)
    return kept, dropped


def _forward_v3(backbone: BaseHRNetV2W18, x: torch.Tensor) -> List[torch.Tensor]:
    if backbone.stem_fused:
        x = backbone.relu(backbone.conv2(backbone.relu(backbone.conv1(x))))
    else:
        x = backbone.relu(backbone.bn1(backbone.conv1(x)))
        x = backbone.relu(backbone.bn2(backbone.conv2(x)))
    x = backbone.layer1(x)

    feats = [backbone.transition1[0](x), backbone.transition1[1](x)]
    feats = backbone.stage2(feats)
    p2_s2 = feats[0]

    feats = [feats[0], feats[1], backbone.transition2[2](feats[1])]
    feats = backbone.stage3(feats)

    if backbone.prune_stage4_p2 and backbone.p2_fold_to_p3 is not None:
        p3_enriched = backbone.p2_fold_to_p3(feats[0], feats[1])
        p4_in = feats[2]
        p5_in = backbone.transition3[3](p4_in)
        outputs = backbone.stage4([p3_enriched, p4_in, p5_in])
    else:
        feats = [feats[0], feats[1], feats[2], backbone.transition3[3](feats[2])]
        feats = backbone.stage4(feats)
        outputs = [feats[1], feats[2], feats[3]]
        if backbone.training:
            outputs[0] = outputs[0] + feats[0].sum() * 0.0

    if backbone.training and not backbone.autopath_deployed:
        backbone._cached_p2_s2 = p2_s2.detach()
        backbone._cached_p3_out = outputs[0]
    else:
        backbone._cached_p2_s2 = None
        backbone._cached_p3_out = None
    return outputs


class AutoPathV3Exp32(HRNetRepStarFast):
    """AutoPath-L2 V3 (Information-Demand-Driven) on exact `HRNetRepStarFast` (`Exp32`) backbone."""

    def __init__(
        self,
        pretrained: bool = True,
        target_cost_ratio: float = 0.65,
        lambda_target: float = 0.45,
        lambda_l1: float = 0.02,
        lambda_synergy: float = 0.06,
        lambda_target_scr: float = 0.03,
        init_logit: float = 1.0,
        pretrained_path: Optional[str] = None,
    ):
        super().__init__(pretrained=pretrained, pretrained_path=pretrained_path)
        _wrap_hrnet_v3(
            self,
            target_cost_ratio=target_cost_ratio,
            lambda_target=lambda_target,
            lambda_l1=lambda_l1,
            lambda_synergy=lambda_synergy,
            lambda_target_scr=lambda_target_scr,
            init_logit=init_logit,
        )
        self._l1_pruned_summary: Dict[str, List[str]] = {}

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        return _forward_v3(self, x)

    def switch_to_deploy(self) -> None:
        if not self.autopath_deployed:
            self.eval()
            kept, dropped = _deploy_layer1_v3(self)
            self._l1_pruned_summary = {"kept_nodes": kept, "dropped_nodes": dropped}
            self.autopath_deployed = True
            self._cached_p2_s2 = None
            self._cached_p3_out = None
        super().switch_to_deploy()


class AutoPathV3HRNet(BaseHRNetV2W18):
    """AutoPath-L2 V3 (Information-Demand-Driven) on exact official `BaseHRNetV2W18` (`HRNet`) backbone."""

    def __init__(
        self,
        pretrained: bool = True,
        target_cost_ratio: float = 0.55,
        lambda_target: float = 0.45,
        lambda_l1: float = 0.02,
        lambda_synergy: float = 0.06,
        lambda_target_scr: float = 0.03,
        init_logit: float = 1.0,
        pretrained_path: Optional[str] = None,
    ):
        super().__init__(pretrained=pretrained, pretrained_path=pretrained_path)
        _wrap_hrnet_v3(
            self,
            target_cost_ratio=target_cost_ratio,
            lambda_target=lambda_target,
            lambda_l1=lambda_l1,
            lambda_synergy=lambda_synergy,
            lambda_target_scr=lambda_target_scr,
            init_logit=init_logit,
        )
        self._l1_pruned_summary: Dict[str, List[str]] = {}

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        return _forward_v3(self, x)

    def switch_to_deploy(self) -> None:
        if not self.autopath_deployed:
            self.eval()
            kept, dropped = _deploy_layer1_v3(self)
            self._l1_pruned_summary = {"kept_nodes": kept, "dropped_nodes": dropped}
            self.autopath_deployed = True
            self._cached_p2_s2 = None
            self._cached_p3_out = None
        super().switch_to_deploy()


def compute_target_aware_scr_loss(
    p2_s2: torch.Tensor,
    p3_out: torch.Tensor,
    batch: Optional[Dict[str, torch.Tensor]],
) -> torch.Tensor:
    """Target-Aware High-Res Detail Fidelity & Background Clutter Suppression on `P3 (80x80)`.

    1. Builds a dilated foreground mask `M_fg` from GT UAV boxes (`batch['bboxes']`, `batch['batch_idx']`).
    2. Preserves Stage2-P2 -> Stage4-P3 high-frequency energy inside `M_fg` (tiny UAV details).
    3. Suppresses background high-frequency clutter ratio `E_bg / (E_fg + eps)` outside `M_fg`.
    """
    B, _, H, W = p3_out.shape
    device = p3_out.device

    with torch.no_grad():
        p2_down = F.avg_pool2d(p2_s2.float(), kernel_size=2, stride=2)
        if p2_down.shape[-2:] != (H, W):
            p2_down = F.interpolate(p2_down, size=(H, W), mode="bilinear", align_corners=False)
        hf_s2 = p2_down - F.avg_pool2d(p2_down, kernel_size=3, stride=1, padding=1)
        e_s2 = (hf_s2.pow(2).mean(dim=1, keepdim=True) + 1e-8).sqrt()

        fg_mask = torch.zeros((B, 1, H, W), device=device, dtype=torch.float32)
        if isinstance(batch, dict) and "bboxes" in batch and "batch_idx" in batch and len(batch["bboxes"]) > 0:
            bboxes = batch["bboxes"].to(device=device, dtype=torch.float32)
            bidx = batch["batch_idx"].to(device=device, dtype=torch.long).view(-1)
            for bi, box in zip(bidx.tolist(), bboxes.tolist()):
                if bi < 0 or bi >= B:
                    continue
                cx, cy, bw, bh = box
                # Dilate tiny UAV boxes by >= 2 grid cells on P3 so edge halo is preserved
                x1 = max(0, int(math.floor((cx - bw * 0.5) * W)) - 2)
                x2 = min(W, int(math.ceil((cx + bw * 0.5) * W)) + 2)
                y1 = max(0, int(math.floor((cy - bh * 0.5) * H)) - 2)
                y2 = min(H, int(math.ceil((cy + bh * 0.5) * H)) + 2)
                if x2 > x1 and y2 > y1:
                    fg_mask[bi, 0, y1:y2, x1:x2] = 1.0

    p3_f = p3_out.float()
    hf_p3 = p3_f - F.avg_pool2d(p3_f, kernel_size=3, stride=1, padding=1)
    e_p3 = (hf_p3.pow(2).mean(dim=1, keepdim=True) + 1e-8).sqrt()

    fg_sum = fg_mask.sum()
    if fg_sum.item() < 1.0:
        # Fallback if batch has no GT boxes
        s2_n = e_s2.flatten(1)
        p3_n = e_p3.flatten(1)
        s2_n = s2_n / s2_n.norm(dim=1, keepdim=True).clamp_min(1e-6)
        p3_n = p3_n / p3_n.norm(dim=1, keepdim=True).clamp_min(1e-6)
        return (1.0 - (s2_n * p3_n).sum(dim=1)).mean()

    bg_mask = 1.0 - fg_mask
    # 1. Foreground UAV high-frequency spatial detail alignment
    s2_fg = (e_s2 * fg_mask).flatten(1)
    p3_fg = (e_p3 * fg_mask).flatten(1)
    s2_fg = s2_fg / s2_fg.norm(dim=1, keepdim=True).clamp_min(1e-6)
    p3_fg = p3_fg / p3_fg.norm(dim=1, keepdim=True).clamp_min(1e-6)
    loss_fg_align = (1.0 - (s2_fg * p3_fg).sum(dim=1)).mean()

    # 2. Background clutter suppression relative to foreground UAV energy (invert SCR)
    mean_fg = (e_p3 * fg_mask).sum() / fg_sum.clamp_min(1.0)
    mean_bg = (e_p3 * bg_mask).sum() / bg_mask.sum().clamp_min(1.0)
    loss_bg_clutter = (mean_bg / (mean_fg + 1e-4)).clamp(0.0, 2.0)

    return loss_fg_align + 0.25 * loss_bg_clutter


@torch.inference_mode()
def _time_backbone_fp16(bb: nn.Module, device: torch.device, batch: int = 8, imgsz: int = 640, warmup: int = 6, iters: int = 16) -> float:
    x = torch.randn(batch, 3, imgsz, imgsz, device=device, dtype=torch.float16)
    for _ in range(warmup):
        _ = bb(x)
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        a = torch.cuda.Event(enable_timing=True)
        b = torch.cuda.Event(enable_timing=True)
        a.record()
        _ = bb(x)
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b) / batch)
    return float(statistics.median(ts))


@torch.inference_mode()
def calibrate_marginal_latency_lut(model: nn.Module, device: torch.device, batch: int = 8, imgsz: int = 640) -> Dict[str, float]:
    """Measure end-to-end marginal FP16 latency `T_full - T_without_archetype` inside the fused backbone!"""
    bb = next((m for m in model.modules() if getattr(m, "autopath_v3", False)), None)
    if bb is None:
        return {}

    summary: Dict[str, float] = {}
    if device.type != "cuda":
        # CPU fallback: already initialized with deploy-state analytical cost
        for m in bb.modules():
            if isinstance(m, AutoNodeBlockV3):
                summary[f"node:{m.tag}"] = float(m.cost.item())
        return summary

    # Build a single deploy-fused reference copy of the entire backbone to measure true end-to-end baseline
    bb_full = _deploy_copy(bb).to(device=device, dtype=torch.float16).eval()
    t_full = _time_backbone_fp16(bb_full, device, batch=batch, imgsz=imgsz)
    bb_full.cpu()
    torch.cuda.empty_cache()
    summary["__backbone_full_ms__"] = t_full

    # Group nodes and edges by structural archetype to measure real marginal end-to-end delta cleanly
    node_cache: Dict[str, float] = {}
    for m in bb.modules():
        if isinstance(m, AutoNodeBlockV3) and not m.is_anchor:
            arch = f"node:{m.block.__class__.__name__}:{m.channels}:{m.hw[0]}x{m.hw[1]}"
            if arch not in node_cache:
                # Toggle ALL non-anchor nodes of this archetype OFF in a temporary copy and divide delta by count
                bb_sub = copy.deepcopy(bb).eval()
                cnt = 0
                for sub_m in bb_sub.modules():
                    if isinstance(sub_m, AutoNodeBlockV3) and not sub_m.is_anchor:
                        sub_arch = f"node:{sub_m.block.__class__.__name__}:{sub_m.channels}:{sub_m.hw[0]}x{sub_m.hw[1]}"
                        if sub_arch == arch:
                            sub_m.freeze_gate(0.0)
                            cnt += 1
                bb_sub.switch_to_deploy()
                bb_sub = bb_sub.to(device=device, dtype=torch.float16).eval()
                t_sub = _time_backbone_fp16(bb_sub, device, batch=batch, imgsz=imgsz)
                bb_sub.cpu()
                torch.cuda.empty_cache()
                marginal = max((t_full - t_sub) / max(cnt, 1), 1e-4)
                node_cache[arch] = marginal
                summary[arch] = marginal
            m.cost.fill_(node_cache[arch])

    edge_cache: Dict[str, float] = {}
    for m in bb.modules():
        if isinstance(m, AutoPathHRModuleV3) and len(m.edges) > 0:
            new_costs = []
            for (i, j) in m.edges:
                arch = f"edge:{m.channels[j]}->{m.channels[i]}:{m.grid_hw[j][0]}->{m.grid_hw[i][0]}"
                if arch not in edge_cache:
                    bb_sub = copy.deepcopy(bb).eval()
                    cnt = 0
                    for sub_m in bb_sub.modules():
                        if isinstance(sub_m, AutoPathHRModuleV3) and len(sub_m.edges) > 0:
                            mask = torch.ones(len(sub_m.edges), dtype=torch.float32)
                            mod_cnt = 0
                            for k, (si, sj) in enumerate(sub_m.edges):
                                sub_arch = f"edge:{sub_m.channels[sj]}->{sub_m.channels[si]}:{sub_m.grid_hw[sj][0]}->{sub_m.grid_hw[si][0]}"
                                if sub_arch == arch:
                                    mask[k] = 0.0
                                    cnt += 1
                                    mod_cnt += 1
                            if mod_cnt > 0:
                                sub_m.freeze_topology(forced_edge_mask=mask)
                    bb_sub.switch_to_deploy()
                    bb_sub = bb_sub.to(device=device, dtype=torch.float16).eval()
                    t_sub = _time_backbone_fp16(bb_sub, device, batch=batch, imgsz=imgsz)
                    bb_sub.cpu()
                    torch.cuda.empty_cache()
                    marginal = max((t_full - t_sub) / max(cnt, 1), 1e-4)
                    edge_cache[arch] = marginal
                    summary[arch] = marginal
                new_costs.append(edge_cache[arch])
            m.edge_costs.copy_(torch.tensor(new_costs, device=m.edge_costs.device, dtype=torch.float32))
    return summary


@torch.no_grad()
def get_binary_topology_vector(model: nn.Module) -> List[int]:
    """Return deterministic flat binary vector of all learnable node & edge gates."""
    vec: List[int] = []
    for m in model.modules():
        if isinstance(m, AutoNodeBlockV3) and not m.is_anchor:
            vec.append(1 if m.is_active() else 0)
        elif isinstance(m, AutoPathHRModuleV3) and m.edge_logits is not None and len(m.edges) > 0:
            fm = m._edge_frozen()
            if fm is not None:
                vec.extend([1 if v >= 0.5 else 0 for v in fm.cpu().tolist()])
            else:
                p = torch.sigmoid(m.edge_logits.float() / max(m.tau, 1e-3)).cpu().tolist()
                vec.extend([1 if v >= 0.5 else 0 for v in p])
    return vec


@torch.no_grad()
def sync_topology_to_ema(src_model: nn.Module, ema_model: Optional[nn.Module]) -> None:
    """Guarantee strict Train == EMA == Deploy topology consistency by copying int8 masks, LUT costs & logits."""
    if ema_model is None:
        return
    src_nodes = [m for m in src_model.modules() if isinstance(m, AutoNodeBlockV3)]
    ema_nodes = [m for m in ema_model.modules() if isinstance(m, AutoNodeBlockV3)]
    for sn, en in zip(src_nodes, ema_nodes):
        en.tau = sn.tau
        en.warmup_lock = sn.warmup_lock
        en.cost.copy_(sn.cost.to(en.cost.device))
        en.frozen_mask.copy_(sn.frozen_mask.to(en.frozen_mask.device))
        if sn.logit is not None and en.logit is not None:
            en.logit.data.copy_(sn.logit.data.to(en.logit.device))
            en.logit.requires_grad_(sn.logit.requires_grad)

    src_mods = [m for m in src_model.modules() if isinstance(m, AutoPathHRModuleV3)]
    ema_mods = [m for m in ema_model.modules() if isinstance(m, AutoPathHRModuleV3)]
    for sm, em in zip(src_mods, ema_mods):
        em.tau = sm.tau
        em.warmup_lock = sm.warmup_lock
        if len(sm.edges) > 0:
            em.edge_costs.copy_(sm.edge_costs.to(em.edge_costs.device))
            em.edge_frozen_mask.copy_(sm.edge_frozen_mask.to(em.edge_frozen_mask.device))
            if sm.edge_logits is not None and em.edge_logits is not None:
                em.edge_logits.data.copy_(sm.edge_logits.data.to(em.edge_logits.device))
                em.edge_logits.requires_grad_(sm.edge_logits.requires_grad)

    src_bb = next((m for m in src_model.modules() if getattr(m, "autopath_v3", False)), None)
    ema_bb = next((m for m in ema_model.modules() if getattr(m, "autopath_v3", False)), None)
    if src_bb is not None and ema_bb is not None:
        ema_bb.autopath_frozen = src_bb.autopath_frozen
        ema_bb._cached_p2_s2 = None
        ema_bb._cached_p3_out = None


@torch.no_grad()
def freeze_v3_topology(model: nn.Module, ema_model: Optional[nn.Module] = None) -> None:
    for m in model.modules():
        if isinstance(m, AutoPathHRModuleV3):
            m.freeze_topology()
        elif getattr(m, "autopath_v3", False):
            for blk in m.layer1:
                if isinstance(blk, AutoNodeBlockV3):
                    blk.freeze_gate()
            m.autopath_frozen = True
    sync_topology_to_ema(model, ema_model)


class AdaptiveTopologyController:
    """Adaptively decides when to freeze V3 topology based on flip-rate, latency target, and val mAP stability."""

    def __init__(
        self,
        warmup_epochs: int = 10,
        min_search_epoch: int = 45,
        max_search_epoch: int = 105,
        window: int = 5,
        max_flip_rate: float = 0.02,
        cost_tol: float = 0.04,
    ):
        self.warmup_epochs = int(warmup_epochs)
        self.min_search_epoch = int(min_search_epoch)
        self.max_search_epoch = int(max_search_epoch)
        self.window = int(window)
        self.max_flip_rate = float(max_flip_rate)
        self.cost_tol = float(cost_tol)
        self.prev_vec: Optional[List[int]] = None
        self.flip_hist: List[float] = []
        self.val_hist: List[float] = []
        self.frozen = False
        self.freeze_epoch: Optional[int] = None
        self.freeze_reason: str = ""

    def step_epoch_start(self, model: nn.Module, epoch: int, ema_model: Optional[nn.Module] = None) -> Dict[str, object]:
        # Restore frozen state cleanly if resuming from a checkpoint frozen in a prior run
        if not self.frozen:
            bb = next((m for m in model.modules() if getattr(m, "autopath_v3", False)), None)
            if (bb is not None and getattr(bb, "autopath_frozen", False)) or any(
                isinstance(m, AutoNodeBlockV3) and not m.is_anchor and int(m.frozen_mask.item()) >= 0
                for m in model.modules()
            ):
                self.frozen = True
                if not self.freeze_reason:
                    self.freeze_reason = "resumed_frozen"
                if bb is not None:
                    bb.autopath_frozen = True

        warmup_lock = epoch < self.warmup_epochs
        if warmup_lock:
            tau = 1.5
            phase = "warmup"
        elif self.frozen:
            tau = 0.25
            phase = "frozen_finetune"
        else:
            prog = min(1.0, float(epoch - self.warmup_epochs) / float(max(1, self.max_search_epoch - self.warmup_epochs)))
            tau = 0.25 + 0.5 * (1.5 - 0.25) * (1.0 + math.cos(math.pi * prog))
            phase = "adaptive_search"

        for m in model.modules():
            if isinstance(m, AutoNodeBlockV3):
                m.warmup_lock = warmup_lock
                m.tau = tau
            elif isinstance(m, AutoPathHRModuleV3):
                m.warmup_lock = warmup_lock
                m.tau = tau
        sync_topology_to_ema(model, ema_model)
        return {"phase": phase, "tau": round(tau, 4), "frozen": self.frozen}

    def step_epoch_end(
        self,
        model: nn.Module,
        epoch: int,
        val_map50_95: float,
        ema_model: Optional[nn.Module] = None,
    ) -> Dict[str, object]:
        stats = collect_autopath_v3_stats(model)
        vec = get_binary_topology_vector(model)
        if self.prev_vec is not None and len(vec) == len(self.prev_vec) and len(vec) > 0:
            flips = sum(a != b for a, b in zip(vec, self.prev_vec)) / float(len(vec))
        else:
            flips = 1.0
        self.prev_vec = vec
        self.flip_hist.append(flips)
        self.val_hist.append(float(val_map50_95))

        bb = next((m for m in model.modules() if getattr(m, "autopath_v3", False)), None)
        target_ratio = float(getattr(bb, "autopath_target_ratio", 0.65)) if bb is not None else 0.65

        if not self.frozen and epoch >= self.min_search_epoch:
            recent_flips = self.flip_hist[-self.window:]
            recent_vals = self.val_hist[-self.window:]
            flip_ok = len(recent_flips) >= self.window and max(recent_flips) <= self.max_flip_rate
            cost_ok = float(stats["active_latency_ratio"]) <= (target_ratio + self.cost_tol)
            val_ok = len(recent_vals) >= self.window and (recent_vals[-1] >= max(recent_vals) - 0.004)

            if flip_ok and cost_ok and val_ok:
                freeze_v3_topology(model, ema_model)
                self.frozen = True
                self.freeze_epoch = epoch + 1
                self.freeze_reason = f"converged(max_flip={max(recent_flips):.3f}, lat={stats['active_latency_ratio']:.3f}, val={recent_vals[-1]:.4f})"
            elif epoch >= self.max_search_epoch:
                freeze_v3_topology(model, ema_model)
                self.frozen = True
                self.freeze_epoch = epoch + 1
                self.freeze_reason = f"max_search_epoch_bound(lat={stats['active_latency_ratio']:.3f})"
        else:
            sync_topology_to_ema(model, ema_model)

        return {
            **stats,
            "flip_rate": round(flips, 4),
            "frozen": self.frozen,
            "freeze_epoch": self.freeze_epoch,
            "freeze_reason": self.freeze_reason,
        }


def compute_autopath_v3_loss(
    model: nn.Module,
    batch: Optional[Dict[str, torch.Tensor]],
    epoch: int = 0,
    warmup_epochs: int = 10,
    ramp_end: int = 30,
) -> Optional[torch.Tensor]:
    """Combined Hard-Cost STE (Marginal Latency) + Information-Value Synergy + Target-Aware SCR Loss."""
    bb = next((m for m in model.modules() if getattr(m, "autopath_v3", False)), None)
    if bb is None:
        return None

    # Pop cached feature refs immediately so no live autograd graph stays pinned on backbone across EMA/save
    p2_s2 = getattr(bb, "_cached_p2_s2", None)
    p3_out = getattr(bb, "_cached_p3_out", None)
    bb._cached_p2_s2 = None
    bb._cached_p3_out = None
    loss_scr = None
    if p2_s2 is not None and p3_out is not None and bb.autopath_lambda_target_scr > 0:
        loss_scr = bb.autopath_lambda_target_scr * compute_target_aware_scr_loss(p2_s2, p3_out, batch)

    if getattr(bb, "autopath_frozen", False) or epoch < warmup_epochs:
        return loss_scr

    ramp = min(1.0, float(epoch - warmup_epochs + 1) / float(max(1, ramp_end - warmup_epochs)))

    hard_weighted: List[torch.Tensor] = []
    probs: List[torch.Tensor] = []
    total_cost = 0.0
    synergy_terms: List[torch.Tensor] = []

    for m in model.modules():
        if isinstance(m, AutoNodeBlockV3):
            g_ste, p = m.gate_ste_and_prob()
            # Information-adjusted effective cost: high-innovation nodes resist blind pruning
            info_protect = 1.0 / (1.0 + 0.5 * m.info_ema.detach().clamp(0.0, 2.0))
            hard_weighted.append(m.cost * info_protect * g_ste)
            total_cost += float((m.cost * info_protect).item())
            if not m.is_anchor:
                probs.append(p)
        elif isinstance(m, AutoPathHRModuleV3) and m.edge_logits is not None and len(m.edges) > 0:
            g_ste, p = m.edge_gates_ste_and_prob()
            nov_protect = 1.0 / (1.0 + 0.5 * m.edge_novelty_ema.detach().clamp(0.0, 1.0))
            eff_c = m.edge_costs * nov_protect
            hard_weighted.append((eff_c * g_ste).sum())
            total_cost += float(eff_c.sum().item())
            probs.extend(p.unbind())
            syn = m.info_synergy_loss()
            if syn is not None:
                synergy_terms.append(syn)

    if not hard_weighted or total_cost <= 0.0:
        return loss_scr

    hard_cost_ratio = torch.stack(hard_weighted).sum() / total_cost
    excess = F.relu(hard_cost_ratio - bb.autopath_target_ratio)
    loss_cost = bb.autopath_lambda_target * (excess ** 2) + bb.autopath_lambda_l1 * hard_cost_ratio

    loss_ent = torch.zeros_like(loss_cost)
    if probs and epoch >= 40:
        p_vec = torch.stack(probs)
        loss_ent = 0.005 * (4.0 * p_vec * (1.0 - p_vec)).mean()

    loss_syn = torch.stack(synergy_terms).mean() * bb.autopath_lambda_synergy if synergy_terms else torch.zeros_like(loss_cost)
    total = ramp * (loss_cost + loss_ent + loss_syn)
    if loss_scr is not None:
        total = total + loss_scr
    return total


@torch.no_grad()
def collect_autopath_v3_stats(model: nn.Module) -> Dict[str, object]:
    nodes_total = nodes_active = edges_total = edges_active = 0
    raw_total = raw_active = 0.0
    kept_nodes, dropped_nodes = [], []
    stage_edges: Dict[str, Dict[str, object]] = {}

    for m in model.modules():
        if getattr(m, "autopath_deployed", False) and hasattr(m, "_l1_pruned_summary"):
            s_l1 = getattr(m, "_l1_pruned_summary") or {}
            kn_l1 = list(s_l1.get("kept_nodes", []))
            dn_l1 = list(s_l1.get("dropped_nodes", []))
            nodes_total += len(kn_l1) + len(dn_l1)
            nodes_active += len(kn_l1)
            kept_nodes.extend(kn_l1)
            dropped_nodes.extend(dn_l1)
        if isinstance(m, AutoNodeBlockV3):
            nodes_total += 1
            rc = float(m.cost.item())
            raw_total += rc
            if m.is_active():
                nodes_active += 1
                raw_active += rc
                kept_nodes.append(m.tag)
            else:
                dropped_nodes.append(m.tag)
        elif isinstance(m, AutoPathHRModuleV3):
            if m.deployed:
                s = m._pruned_summary
                kn, dn = list(s.get("kept_nodes", [])), list(s.get("dropped_nodes", []))
                ke, de = list(s.get("kept_edges", [])), list(s.get("dropped_edges", []))
                nodes_total += len(kn) + len(dn)
                nodes_active += len(kn)
                edges_total += len(ke) + len(de)
                edges_active += len(ke)
                kept_nodes.extend(kn)
                dropped_nodes.extend(dn)
                stage_edges[m.stage_tag] = {"kept_edges": ke, "dropped_edges": de}
            elif m.edge_logits is not None and len(m.edges) > 0:
                fm = m._edge_frozen()
                if fm is not None:
                    mask = (fm >= 0.5).cpu().tolist()
                else:
                    mask = (torch.sigmoid(m.edge_logits.float() / max(m.tau, 1e-3)) >= 0.5).cpu().tolist()
                rcs = m.edge_costs.cpu().tolist()
                ke, de = [], []
                for e, keep, rc in zip(m.edges, mask, rcs):
                    edges_total += 1
                    raw_total += float(rc)
                    if keep:
                        edges_active += 1
                        raw_active += float(rc)
                        ke.append(list(e))
                    else:
                        de.append(list(e))
                stage_edges[m.stage_tag] = {"kept_edges": ke, "dropped_edges": de}

    return {
        "nodes_active": nodes_active,
        "nodes_total": nodes_total,
        "edges_active": edges_active,
        "edges_total": edges_total,
        "active_latency_ratio": (raw_active / raw_total) if raw_total > 0 else 0.0,
        "kept_nodes": kept_nodes,
        "dropped_nodes": dropped_nodes,
        "stage_edges": stage_edges,
    }
