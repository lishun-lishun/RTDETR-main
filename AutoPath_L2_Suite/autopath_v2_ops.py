# -*- coding: utf-8 -*-
"""
AutoPath-L2 V2: Latency-Grounded, Synergy-Coupled, High-Res Fidelity Self-Learning Backbones
============================================================================================
Addresses all 5 core limitations of AutoPath-L2 V1 while keeping 0.00 ms deploy overhead:
  1. Hard-Cost STE + Unclipped Annealed Sigmoid (`tau: 1.5 -> 0.25`) + 10x Gate LR:
     Eliminates soft-vs-hard pruning gap and clipped-gate gradient saturation.
  2. Branch-Coupled Node-Path Synergy Loss + Min-Depth Safety Floor (`>=1` anchor block/branch):
     Explicitly couples path retention to source-branch node vitality and prevents branch collapse.
  3. High-Res Feature Fidelity (`HF-Fidelity` Stage2-P2 -> Stage4-P3) + HR Cost Protection:
     Preserves tiny-UAV high-frequency spatial detail without any extra teacher model.
  4. Deploy-State Measured GPU Latency LUT (`copy.deepcopy(blk).fuse()` -> CUDA Event ms):
     Grounds every node & path cost in real fused deployment latency on the target GPU.
  5. 3-Phase Curriculum (Warmup 0-10 -> Joint Search 10-95 -> Frozen Topology Fine-Tune 95-150):
     Eliminates late-epoch topology oscillation and lets BN/weights fully adapt to final pruned graph.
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


def annealed_ste_gate(logit: torch.Tensor, tau: float = 1.0, frozen_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """Unclipped temperature-annealed sigmoid + exact binary STE `{0, 1}`."""
    if frozen_mask is not None:
        m = frozen_mask.to(device=logit.device, dtype=torch.float32)
        return m, m
    p = torch.sigmoid(logit.float() / max(float(tau), 1e-3))
    g_hard = (p >= 0.5).to(p.dtype)
    g_ste = g_hard + (p - p.detach())
    return g_ste, p


def _deploy_copy_block(block: nn.Module) -> nn.Module:
    """Return a fused deploy-state deepcopy of a single block for accurate latency/MAC measurement."""
    b = copy.deepcopy(block).eval()
    if hasattr(b, "switch_to_deploy") and callable(b.switch_to_deploy):
        b.switch_to_deploy()
    else:
        for sub in b.modules():
            if sub is not b and hasattr(sub, "switch_to_deploy") and callable(sub.switch_to_deploy):
                sub.switch_to_deploy()
    return b


def _analytical_deploy_cost(mod: nn.Module, c_in: int, hw_in: Tuple[int, int]) -> float:
    """Fallback deploy-state MACs + memory proxy (used only when CUDA is unavailable)."""
    h, w = int(hw_in[0]), int(hw_in[1])
    macs = 0.0
    cur_h, cur_w = h, w
    for m in mod.modules():
        if isinstance(m, nn.Conv2d):
            kh, kw = m.kernel_size if isinstance(m.kernel_size, tuple) else (m.kernel_size, m.kernel_size)
            sh, sw = m.stride if isinstance(m.stride, tuple) else (m.stride, m.stride)
            cur_h, cur_w = max(1, cur_h // sh), max(1, cur_w // sw)
            macs += cur_h * cur_w * m.out_channels * (m.in_channels / max(1, m.groups)) * kh * kw
    mem_proxy = 4.0 * h * w * c_in * 10.0
    return float(max(macs + mem_proxy, 1.0))


@torch.inference_mode()
def _measure_deploy_latency_ms(mod: nn.Module, c_in: int, hw_in: Tuple[int, int], device: torch.device, batch: int = 8) -> float:
    """Measure real FP16 fused latency (ms) of a deploy-state block/edge on the active GPU."""
    if device.type != "cuda":
        return _analytical_deploy_cost(mod, c_in, hw_in)
    m = mod.to(device=device, dtype=torch.float16).eval()
    x = torch.randn(batch, c_in, int(hw_in[0]), int(hw_in[1]), device=device, dtype=torch.float16)
    for _ in range(8):
        _ = m(x)
    torch.cuda.synchronize()
    times = []
    for _ in range(20):
        a = torch.cuda.Event(enable_timing=True)
        b = torch.cuda.Event(enable_timing=True)
        a.record()
        _ = m(x)
        b.record()
        b.synchronize()
        times.append(a.elapsed_time(b) / batch)
    m.cpu()
    return float(max(statistics.median(times), 1e-4))


class AutoNodeBlockV2(nn.Module):
    """Learnable unclipped-sigmoid STE node gate with anchor support, deploy-state cost, and topology freeze."""

    def __init__(
        self,
        block: nn.Module,
        channels: int,
        hw: Tuple[int, int],
        tag: str,
        *,
        is_anchor: bool = False,
        hr_scale: float = 1.0,
        init_logit: float = 1.0,
    ):
        super().__init__()
        self.block = block
        self.channels = int(channels)
        self.hw = (int(hw[0]), int(hw[1]))
        self.tag = str(tag)
        self.is_anchor = bool(is_anchor)
        self.hr_scale = float(hr_scale)
        self.tau = 1.5
        self.warmup_lock = True

        # Estimate initial deploy-state cost analytically (later overwritten by GPU LUT calibration)
        dep_blk = _deploy_copy_block(block)
        raw_cost = _analytical_deploy_cost(dep_blk, self.channels, self.hw)
        self.register_buffer("raw_cost", torch.tensor(raw_cost, dtype=torch.float32))
        self.register_buffer("cost", torch.tensor(raw_cost * self.hr_scale, dtype=torch.float32))
        # int8 so Ultralytics ModelEMA (is_floating_point) never corrupts frozen topology masks
        self.register_buffer("frozen_mask", torch.tensor(-1, dtype=torch.int8))

        if self.is_anchor:
            self.logit: Optional[nn.Parameter] = None
        else:
            self.logit = nn.Parameter(torch.tensor(float(init_logit), dtype=torch.float32))

    def _get_frozen(self) -> Optional[torch.Tensor]:
        if int(self.frozen_mask.item()) >= 0:
            return self.frozen_mask.to(dtype=torch.float32)
        return None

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
    def freeze_gate(self) -> None:
        if self.is_anchor or self.logit is None:
            self.frozen_mask.fill_(1)
            return
        self.frozen_mask.fill_(1 if self.is_active() else 0)
        self.logit.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.is_anchor or self.logit is None:
            return self.block(x)
        fm_i = int(self.frozen_mask.item())
        if fm_i == 0:
            return x
        if fm_i == 1 or self.warmup_lock:
            return self.block(x)
        g_ste, _ = self.gate_ste_and_prob()
        if not self.training and g_ste.item() < 0.5:
            return x
        y = self.block(x)
        return x + g_ste.to(dtype=x.dtype) * (y - x)


class AutoPathHRModuleV2(nn.Module):
    """Wraps `_HighResolutionModule` with V2 Node-Path Synergy, Min-Depth Anchor, and Deploy-State LUT."""

    def __init__(
        self,
        hr_mod: _HighResolutionModule,
        channels: Sequence[int],
        grid_hw: Sequence[Tuple[int, int]],
        stage_tag: str,
        *,
        hr_cost_scale: float = 0.55,
        init_logit: float = 1.0,
    ):
        super().__init__()
        self.num_branches = int(hr_mod.num_branches)
        self.channels = tuple(int(c) for c in channels)
        self.grid_hw = tuple((int(h), int(w)) for h, w in grid_hw)
        self.stage_tag = str(stage_tag)
        self.hr_cost_scale = float(hr_cost_scale)
        self.deployed = False
        self.tau = 1.5
        self.warmup_lock = True
        self.relu = nn.ReLU(inplace=True)

        # Wrap branch blocks; protect last block of each branch as anchor (min depth = 1 -> no identity collapse)
        wrapped_branches = []
        for b_idx, br in enumerate(hr_mod.branches):
            c_b = self.channels[b_idx]
            hw_b = self.grid_hw[b_idx]
            # Protect high-resolution P2 (160) & P3 (80) nodes from excessive latency pressure
            b_hr_scale = self.hr_cost_scale if hw_b[0] >= 80 else 1.0
            n_blk = len(br)
            new_blks = []
            for k_idx, blk in enumerate(br):
                is_anchor = (k_idx == n_blk - 1)
                new_blks.append(
                    AutoNodeBlockV2(
                        blk,
                        channels=c_b,
                        hw=hw_b,
                        tag=f"{stage_tag}.b{b_idx}.k{k_idx}",
                        is_anchor=is_anchor,
                        hr_scale=b_hr_scale,
                        init_logit=init_logit,
                    )
                )
            wrapped_branches.append(nn.Sequential(*new_blks))
        self.branches = nn.ModuleList(wrapped_branches)

        # Wrap cross-scale fusion paths with deploy-state cost & top-down HR protection
        self.fuse_layers = hr_mod.fuse_layers
        edges: List[Tuple[int, int]] = []
        edge_raw_costs: List[float] = []
        edge_hr_scales: List[float] = []
        if self.num_branches > 1:
            for i in range(self.num_branches):
                for j in range(self.num_branches):
                    op = self.fuse_layers[i][j]
                    if i != j and op is not None:
                        edges.append((i, j))
                        dep_op = fuse_sequential_conv_bn(copy.deepcopy(op).eval())
                        rc = _analytical_deploy_cost(dep_op, self.channels[j], self.grid_hw[j])
                        # Top-down semantic guidance into P2/P3 gets HR protection
                        sc = self.hr_cost_scale if (j > i and self.grid_hw[i][0] >= 80) else 1.0
                        edge_raw_costs.append(rc)
                        edge_hr_scales.append(sc)

        self.edges: Tuple[Tuple[int, int], ...] = tuple(edges)
        self.edge_hr_scales: Tuple[float, ...] = tuple(edge_hr_scales)
        if edges:
            self.edge_logits: Optional[nn.Parameter] = nn.Parameter(
                torch.full((len(edges),), float(init_logit), dtype=torch.float32)
            )
            self.register_buffer("edge_raw_costs", torch.tensor(edge_raw_costs, dtype=torch.float32))
            self.register_buffer(
                "edge_costs",
                torch.tensor([r * s for r, s in zip(edge_raw_costs, edge_hr_scales)], dtype=torch.float32),
            )
            self.register_buffer("edge_frozen_mask", torch.full((len(edges),), -1, dtype=torch.int8))
        else:
            self.edge_logits = None
            self.register_buffer("edge_raw_costs", torch.zeros(0, dtype=torch.float32))
            self.register_buffer("edge_costs", torch.zeros(0, dtype=torch.float32))
            self.register_buffer("edge_frozen_mask", torch.zeros(0, dtype=torch.int8))

        self._deploy_edges: Tuple[Tuple[int, int, bool], ...] = ()
        self._pruned_summary: Dict[str, object] = {}

    def _edge_frozen(self) -> Optional[torch.Tensor]:
        if len(self.edges) > 0 and int(self.edge_frozen_mask[0].item()) >= 0:
            return self.edge_frozen_mask.to(dtype=torch.float32)
        return None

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

    def branch_vitalities(self) -> List[torch.Tensor]:
        """Differentiable vitality `a_b in [0, 1]` of each branch (mean active non-anchor + anchor nodes)."""
        vits = []
        for br in self.branches:
            gs = [blk.gate_ste_and_prob()[0] for blk in br if isinstance(blk, AutoNodeBlockV2)]
            if gs:
                vits.append(torch.stack(gs).mean())
            else:
                vits.append(torch.ones((), device=self.edge_costs.device, dtype=torch.float32))
        return vits

    def synergy_loss(self) -> Optional[torch.Tensor]:
        """Explicit Node-Path Synergy: penalizes keeping edges whose source branch vitality is low."""
        g_edge, _ = self.edge_gates_ste_and_prob()
        if g_edge is None or self.warmup_lock or self._edge_frozen() is not None:
            return None
        vits = self.branch_vitalities()
        terms = []
        for idx, (i, j) in enumerate(self.edges):
            # If source branch j has low node vitality (1 - a_j), penalize keeping outgoing path j -> i
            terms.append(g_edge[idx] * (1.0 - vits[j]))
        return torch.stack(terms).mean() if terms else None

    @torch.no_grad()
    def freeze_topology(self) -> None:
        for br in self.branches:
            for blk in br:
                if isinstance(blk, AutoNodeBlockV2):
                    blk.freeze_gate()
        if self.edge_logits is not None and len(self.edges) > 0:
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
                if isinstance(blk, AutoNodeBlockV2):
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
            outs[i] = outs[i] + g_ste[idx].to(dtype=z.dtype) * z
            touched[i] = True
        for i in range(self.num_branches):
            if touched[i]:
                outs[i] = F.relu(outs[i], inplace=False)
        return outs


def _wrap_hrnet_v2(
    backbone: BaseHRNetV2W18,
    *,
    target_cost_ratio: float = 0.65,
    lambda_target: float = 0.45,
    lambda_l1: float = 0.02,
    lambda_synergy: float = 0.05,
    lambda_hf: float = 0.02,
    hr_cost_scale: float = 0.55,
    init_logit: float = 1.0,
) -> None:
    backbone.autopath_v2 = True
    backbone.autopath_target_ratio = float(target_cost_ratio)
    backbone.autopath_lambda_target = float(lambda_target)
    backbone.autopath_lambda_l1 = float(lambda_l1)
    backbone.autopath_lambda_synergy = float(lambda_synergy)
    backbone.autopath_lambda_hf = float(lambda_hf)
    backbone.autopath_hr_cost_scale = float(hr_cost_scale)
    backbone.autopath_deployed = False
    backbone.autopath_frozen = False
    backbone._last_hf_loss: Optional[torch.Tensor] = None

    # Layer1: keep layer1[0] (64->256) fixed; wrap layer1[1..N-1] as learnable nodes (layer1[-1] NOT anchor so up to 3 blocks can prune)
    if len(backbone.layer1) > 1:
        new_l1: List[nn.Module] = [backbone.layer1[0]]
        for k in range(1, len(backbone.layer1)):
            new_l1.append(
                AutoNodeBlockV2(
                    backbone.layer1[k],
                    channels=256,
                    hw=(160, 160),
                    tag=f"layer1.k{k}",
                    is_anchor=(k == 1),  # guarantee at least 2 Layer1 bottlenecks remain
                    hr_scale=1.0,
                    init_logit=init_logit,
                )
            )
        backbone.layer1 = nn.Sequential(*new_l1)

    backbone.stage2 = nn.Sequential(*[
        AutoPathHRModuleV2(m, (18, 36), ((160, 160), (80, 80)), f"stage2.m{idx}", hr_cost_scale=hr_cost_scale, init_logit=init_logit)
        if isinstance(m, _HighResolutionModule) else m
        for idx, m in enumerate(backbone.stage2)
    ])
    backbone.stage3 = nn.Sequential(*[
        AutoPathHRModuleV2(m, (18, 36, 72), ((160, 160), (80, 80), (40, 40)), f"stage3.m{idx}", hr_cost_scale=hr_cost_scale, init_logit=init_logit)
        if isinstance(m, _HighResolutionModule) else m
        for idx, m in enumerate(backbone.stage3)
    ])
    if backbone.prune_stage4_p2:
        s4_ch, s4_hw = (36, 72, 144), ((80, 80), (40, 40), (20, 20))
    else:
        s4_ch, s4_hw = (18, 36, 72, 144), ((160, 160), (80, 80), (40, 40), (20, 20))
    backbone.stage4 = nn.Sequential(*[
        AutoPathHRModuleV2(m, s4_ch, s4_hw, f"stage4.m{idx}", hr_cost_scale=hr_cost_scale, init_logit=init_logit)
        if isinstance(m, _HighResolutionModule) else m
        for idx, m in enumerate(backbone.stage4)
    ])


def _compute_hf_fidelity_loss(p2_s2: torch.Tensor, p3_out: torch.Tensor) -> torch.Tensor:
    """Zero-inference-cost High-Frequency Detail Fidelity between Stage-2 P2 (detached anchor) and Stage-4 P3."""
    with torch.no_grad():
        p2_down = F.avg_pool2d(p2_s2.float(), kernel_size=2, stride=2)
        hf_s2 = p2_down - F.avg_pool2d(p2_down, kernel_size=3, stride=1, padding=1)
        e_s2 = hf_s2.pow(2).mean(dim=1, keepdim=True).sqrt()  # [B, 1, H, W]
        e_s2 = e_s2.flatten(1)
        e_s2 = e_s2 / e_s2.norm(dim=1, keepdim=True).clamp_min(1e-6)

    p3_f = p3_out.float()
    hf_p3 = p3_f - F.avg_pool2d(p3_f, kernel_size=3, stride=1, padding=1)
    e_p3 = (hf_p3.pow(2).mean(dim=1, keepdim=True) + 1e-8).sqrt().flatten(1)
    e_p3 = e_p3 / e_p3.norm(dim=1, keepdim=True).clamp_min(1e-6)
    return (1.0 - (e_s2 * e_p3).sum(dim=1)).mean()


def _deploy_layer1_v2(backbone: BaseHRNetV2W18) -> Tuple[List[str], List[str]]:
    kept, dropped, live_l1 = [], [], []
    for blk in backbone.layer1:
        if isinstance(blk, AutoNodeBlockV2):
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


def _forward_with_hf_fidelity(backbone: BaseHRNetV2W18, x: torch.Tensor) -> List[torch.Tensor]:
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
        backbone._last_hf_loss = _compute_hf_fidelity_loss(p2_s2, outputs[0])
    else:
        backbone._last_hf_loss = None
    return outputs


class AutoPathV2Exp32(HRNetRepStarFast):
    """AutoPath-L2 V2 on exact `HRNetRepStarFast` (`Exp32`) backbone."""

    def __init__(
        self,
        pretrained: bool = True,
        target_cost_ratio: float = 0.65,
        lambda_target: float = 0.45,
        lambda_l1: float = 0.02,
        lambda_synergy: float = 0.05,
        lambda_hf: float = 0.02,
        hr_cost_scale: float = 0.55,
        init_logit: float = 1.0,
        pretrained_path: Optional[str] = None,
    ):
        super().__init__(pretrained=pretrained, pretrained_path=pretrained_path)
        _wrap_hrnet_v2(
            self,
            target_cost_ratio=target_cost_ratio,
            lambda_target=lambda_target,
            lambda_l1=lambda_l1,
            lambda_synergy=lambda_synergy,
            lambda_hf=lambda_hf,
            hr_cost_scale=hr_cost_scale,
            init_logit=init_logit,
        )
        self._l1_pruned_summary: Dict[str, List[str]] = {}

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        return _forward_with_hf_fidelity(self, x)

    def switch_to_deploy(self) -> None:
        if not self.autopath_deployed:
            self.eval()
            kept, dropped = _deploy_layer1_v2(self)
            self._l1_pruned_summary = {"kept_nodes": kept, "dropped_nodes": dropped}
            self.autopath_deployed = True
            self._last_hf_loss = None
        super().switch_to_deploy()


class AutoPathV2HRNet(BaseHRNetV2W18):
    """AutoPath-L2 V2 on exact official `BaseHRNetV2W18` (`HRNet`) backbone."""

    def __init__(
        self,
        pretrained: bool = True,
        target_cost_ratio: float = 0.55,
        lambda_target: float = 0.45,
        lambda_l1: float = 0.02,
        lambda_synergy: float = 0.05,
        lambda_hf: float = 0.02,
        hr_cost_scale: float = 0.55,
        init_logit: float = 1.0,
        pretrained_path: Optional[str] = None,
    ):
        super().__init__(pretrained=pretrained, pretrained_path=pretrained_path)
        _wrap_hrnet_v2(
            self,
            target_cost_ratio=target_cost_ratio,
            lambda_target=lambda_target,
            lambda_l1=lambda_l1,
            lambda_synergy=lambda_synergy,
            lambda_hf=lambda_hf,
            hr_cost_scale=hr_cost_scale,
            init_logit=init_logit,
        )
        self._l1_pruned_summary: Dict[str, List[str]] = {}

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        return _forward_with_hf_fidelity(self, x)

    def switch_to_deploy(self) -> None:
        if not self.autopath_deployed:
            self.eval()
            kept, dropped = _deploy_layer1_v2(self)
            self._l1_pruned_summary = {"kept_nodes": kept, "dropped_nodes": dropped}
            self.autopath_deployed = True
            self._last_hf_loss = None
        super().switch_to_deploy()


@torch.inference_mode()
def calibrate_deploy_latency_lut(model: nn.Module, device: torch.device, batch: int = 8) -> Dict[str, float]:
    """Measure real deploy-state FP16 GPU latency (ms) for every unique node/path archetype and update cost buffers."""
    cache: Dict[str, float] = {}
    summary: Dict[str, float] = {}
    for m in model.modules():
        if isinstance(m, AutoNodeBlockV2):
            key = f"node:{m.block.__class__.__name__}:{m.channels}:{m.hw[0]}x{m.hw[1]}"
            if key not in cache:
                dep = _deploy_copy_block(m.block)
                cache[key] = _measure_deploy_latency_ms(dep, m.channels, m.hw, device=device, batch=batch)
            lat = cache[key]
            m.raw_cost.fill_(lat)
            m.cost.fill_(lat * m.hr_scale)
            summary[key] = lat
        elif isinstance(m, AutoPathHRModuleV2) and len(m.edges) > 0:
            new_raw, new_scaled = [], []
            for (i, j), sc in zip(m.edges, m.edge_hr_scales):
                op = m.fuse_layers[i][j]
                key = f"edge:{m.channels[j]}->{m.channels[i]}:{m.grid_hw[j][0]}->{m.grid_hw[i][0]}"
                if key not in cache:
                    dep_op = fuse_sequential_conv_bn(copy.deepcopy(op).eval())
                    cache[key] = _measure_deploy_latency_ms(dep_op, m.channels[j], m.grid_hw[j], device=device, batch=batch)
                lat = cache[key]
                new_raw.append(lat)
                new_scaled.append(lat * sc)
                summary[key] = lat
            m.edge_raw_costs.copy_(torch.tensor(new_raw, device=m.edge_raw_costs.device, dtype=torch.float32))
            m.edge_costs.copy_(torch.tensor(new_scaled, device=m.edge_costs.device, dtype=torch.float32))
    return summary


def update_autopath_v2_schedule(
    model: nn.Module,
    epoch: int,
    warmup_epochs: int = 10,
    freeze_epoch: int = 95,
    tau_start: float = 1.5,
    tau_end: float = 0.25,
) -> Dict[str, object]:
    """3-phase curriculum: Warmup (0..10) -> Annealed Joint Search (10..95) -> Frozen Topology Fine-Tune (95..150)."""
    warmup_lock = epoch < warmup_epochs
    if epoch < warmup_epochs:
        tau = tau_start
        phase = "warmup"
    elif epoch >= freeze_epoch:
        tau = tau_end
        phase = "frozen_finetune"
    else:
        prog = float(epoch - warmup_epochs) / float(max(1, freeze_epoch - warmup_epochs))
        tau = tau_end + 0.5 * (tau_start - tau_end) * (1.0 + math.cos(math.pi * prog))
        phase = "joint_search"

    for m in model.modules():
        if isinstance(m, AutoNodeBlockV2):
            m.warmup_lock = warmup_lock
            m.tau = tau
        elif isinstance(m, AutoPathHRModuleV2):
            m.warmup_lock = warmup_lock
            m.tau = tau
            if epoch >= freeze_epoch:
                m.freeze_topology()
        elif getattr(m, "autopath_v2", False) and epoch >= freeze_epoch and not getattr(m, "autopath_frozen", False):
            for blk in m.layer1:
                if isinstance(blk, AutoNodeBlockV2):
                    blk.freeze_gate()
            m.autopath_frozen = True

    return {"phase": phase, "tau": round(tau, 4), "warmup_lock": warmup_lock, "frozen": epoch >= freeze_epoch}


def compute_autopath_v2_loss(
    model: nn.Module,
    epoch: int = 0,
    warmup_epochs: int = 10,
    ramp_end: int = 30,
    freeze_epoch: int = 95,
) -> Optional[torch.Tensor]:
    """Combined Hard-Cost STE + Entropy + Node-Path Synergy + HF-Fidelity loss."""
    bb = next((m for m in model.modules() if getattr(m, "autopath_v2", False)), None)
    if bb is None:
        return None

    # Always pop _last_hf_loss so no autograd graph tensor stays attached across EMA/deepcopy/save
    hf = getattr(bb, "_last_hf_loss", None)
    bb._last_hf_loss = None

    # In frozen fine-tune phase (epoch >= freeze_epoch), only keep tiny HF-Fidelity regularization
    if epoch >= freeze_epoch or getattr(bb, "autopath_frozen", False):
        return (bb.autopath_lambda_hf * hf) if hf is not None else None

    if epoch < warmup_epochs:
        return None

    ramp = min(1.0, float(epoch - warmup_epochs + 1) / float(max(1, ramp_end - warmup_epochs)))

    hard_weighted: List[torch.Tensor] = []
    probs: List[torch.Tensor] = []
    total_cost = 0.0
    synergy_terms: List[torch.Tensor] = []

    for m in model.modules():
        if isinstance(m, AutoNodeBlockV2):
            g_ste, p = m.gate_ste_and_prob()
            c = m.cost
            hard_weighted.append(c * g_ste)
            total_cost += float(c.item())
            if not m.is_anchor:
                probs.append(p)
        elif isinstance(m, AutoPathHRModuleV2) and m.edge_logits is not None and len(m.edges) > 0:
            g_ste, p = m.edge_gates_ste_and_prob()
            hard_weighted.append((m.edge_costs * g_ste).sum())
            total_cost += float(m.edge_costs.sum().item())
            probs.extend(p.unbind())
            syn = m.synergy_loss()
            if syn is not None:
                synergy_terms.append(syn)

    if not hard_weighted or total_cost <= 0.0:
        return None

    # 1. Hard-Cost STE loss (eliminates soft-vs-hard gap!)
    hard_cost_ratio = torch.stack(hard_weighted).sum() / total_cost
    excess = F.relu(hard_cost_ratio - bb.autopath_target_ratio)
    loss_cost = bb.autopath_lambda_target * (excess ** 2) + bb.autopath_lambda_l1 * hard_cost_ratio

    # 2. Late-search binarization entropy push (reduces threshold oscillation before freeze)
    loss_ent = torch.zeros_like(loss_cost)
    if probs and epoch >= (warmup_epochs + freeze_epoch) // 2:
        p_vec = torch.stack(probs)
        loss_ent = 0.005 * (4.0 * p_vec * (1.0 - p_vec)).mean()

    # 3. Node-Path Synergy loss
    loss_syn = torch.stack(synergy_terms).mean() * bb.autopath_lambda_synergy if synergy_terms else torch.zeros_like(loss_cost)

    # 4. High-Res Feature Fidelity loss (popped at top of function)
    loss_hf = (bb.autopath_lambda_hf * hf) if hf is not None else torch.zeros_like(loss_cost)

    return ramp * (loss_cost + loss_ent + loss_syn) + loss_hf


@torch.no_grad()
def sync_autopath_v2_to_ema(src_model: nn.Module, ema_model: Optional[nn.Module]) -> None:
    """Sync V2 curriculum attributes, int8 frozen topology masks, and LUT cost buffers onto Ultralytics ModelEMA."""
    if ema_model is None:
        return
    src_mods = dict(src_model.named_modules())
    for name, em in ema_model.named_modules():
        sm = src_mods.get(name)
        if sm is None:
            continue
        if isinstance(em, AutoNodeBlockV2) and isinstance(sm, AutoNodeBlockV2):
            em.tau = sm.tau
            em.warmup_lock = sm.warmup_lock
            em.raw_cost.copy_(sm.raw_cost.to(em.raw_cost.device))
            em.cost.copy_(sm.cost.to(em.cost.device))
            em.frozen_mask.copy_(sm.frozen_mask.to(em.frozen_mask.device))
        elif isinstance(em, AutoPathHRModuleV2) and isinstance(sm, AutoPathHRModuleV2):
            em.tau = sm.tau
            em.warmup_lock = sm.warmup_lock
            em.edge_raw_costs.copy_(sm.edge_raw_costs.to(em.edge_raw_costs.device))
            em.edge_costs.copy_(sm.edge_costs.to(em.edge_costs.device))
            em.edge_frozen_mask.copy_(sm.edge_frozen_mask.to(em.edge_frozen_mask.device))
        elif getattr(em, "autopath_v2", False) and getattr(sm, "autopath_v2", False):
            em.autopath_frozen = sm.autopath_frozen
            em._last_hf_loss = None


@torch.no_grad()
def collect_autopath_v2_stats(model: nn.Module) -> Dict[str, object]:
    """Collect active/pruned counts, raw deploy latency ratio, and full topology."""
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
        if isinstance(m, AutoNodeBlockV2):
            nodes_total += 1
            rc = float(m.raw_cost.item())
            raw_total += rc
            if m.is_active():
                nodes_active += 1
                raw_active += rc
                kept_nodes.append(m.tag)
            else:
                dropped_nodes.append(m.tag)
        elif isinstance(m, AutoPathHRModuleV2):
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
                rcs = m.edge_raw_costs.cpu().tolist()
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
