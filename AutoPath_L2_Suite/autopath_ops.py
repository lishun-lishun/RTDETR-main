# -*- coding: utf-8 -*-
"""
AutoPath-L2: End-to-End Self-Learning Node & Path Selection Backbones
=====================================================================
Upgrades L2 from fixed-budget fusion-edge routing to fully self-learning,
hardware-aware joint **Node (residual block)** + **Path (cross-scale fusion edge)**
selection across Stage 1-4, supporting BOTH:
  - `AutoPathExp32` (exact `HRNetRepStarFast` base + pretrained `hrnetv2_w18` weights)
  - `AutoPathHRNet` (exact `BaseHRNetV2W18` base + pretrained `hrnetv2_w18` weights)

Key properties:
  1. Zero manual budget: every node and every cross-scale path owns a learnable
     stretched-sigmoid STE gate (`AutoGate`), freely choosing what to keep or drop.
  2. Exact Epoch-0 pretrained continuity: all gates initialize at `g_hard = 1.0`
     (`logit = 1.2`, `g_soft = 0.876`, non-saturated gradient).
  3. Zero train-to-deploy accuracy gap & direct acceleration via standard `model.fuse()`:
     forward uses exact binary `g_hard in {0, 1}` via STE; `switch_to_deploy()`
     (called automatically by Ultralytics `model.fuse()`) physically deletes every
     `g_hard == 0` node and path, unwraps surviving nodes back to raw blocks, compiles
     surviving edges into a flat tuple, and fuses all Conv+BN pairs.
"""
from __future__ import annotations

import copy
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


def stretched_sigmoid(logit: torch.Tensor) -> torch.Tensor:
    """Stretched hard-sigmoid in [0, 1] with healthy non-zero gradient around logit in [-1.5, +1.5]."""
    return (1.4 * torch.sigmoid(logit.float()) - 0.2).clamp(0.0, 1.0)


def ste_binary_gate(logit: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return `(g_ste, g_soft)` where `g_ste` is exact `{0.0, 1.0}` in forward and carries `g_soft` gradient."""
    g_soft = stretched_sigmoid(logit)
    g_hard = (g_soft >= 0.5).to(g_soft.dtype)
    g_ste = g_hard + (g_soft - g_soft.detach())
    return g_ste, g_soft


def _estimate_block_cost(block: nn.Module, channels: int, hw: Tuple[int, int]) -> float:
    """Analytical compute + memory proxy for a residual block at resolution `(H, W)`."""
    h, w = int(hw[0]), int(hw[1])
    macs = 0.0
    for m in block.modules():
        if isinstance(m, nn.Conv2d):
            kh, kw = m.kernel_size if isinstance(m.kernel_size, tuple) else (m.kernel_size, m.kernel_size)
            sh, sw = m.stride if isinstance(m.stride, tuple) else (m.stride, m.stride)
            oh, ow = max(1, h // sh), max(1, w // sw)
            macs += oh * ow * m.out_channels * (m.in_channels / max(1, m.groups)) * kh * kw
    # Add memory-access pressure term so 160x160 P2 blocks carry realistic latency weight
    mem_proxy = 4.0 * h * w * channels * 12.0
    return float(max(macs + mem_proxy, 1.0))


def _estimate_edge_cost(op: nn.Module, c_in: int, c_out: int, hw_in: Tuple[int, int], hw_out: Tuple[int, int]) -> float:
    """Analytical compute + memory proxy for a cross-scale fusion path `j -> i`."""
    h_in, w_in = int(hw_in[0]), int(hw_in[1])
    h_out, w_out = int(hw_out[0]), int(hw_out[1])
    macs = 0.0
    cur_h, cur_w = h_in, w_in
    for m in op.modules():
        if isinstance(m, nn.Conv2d):
            kh, kw = m.kernel_size if isinstance(m.kernel_size, tuple) else (m.kernel_size, m.kernel_size)
            sh, sw = m.stride if isinstance(m.stride, tuple) else (m.stride, m.stride)
            cur_h, cur_w = max(1, cur_h // sh), max(1, cur_w // sw)
            macs += cur_h * cur_w * m.out_channels * (m.in_channels / max(1, m.groups)) * kh * kw
    mem_proxy = 4.0 * (h_in * w_in * c_in + h_out * w_out * c_out) * 8.0
    return float(max(macs + mem_proxy, 1.0))


class AutoNodeBlock(nn.Module):
    """Learnable STE node gate around any shape-preserving residual block `B(x)`.

    Forward: `x + g * (B(x) - x)`:
      - `g_hard == 1`: exact `B(x)` (bit-identical to pretrained block)
      - `g_hard == 0`: exact `x` (pure identity skip; physically deleted on `switch_to_deploy()`)
    """

    def __init__(self, block: nn.Module, cost: float, tag: str, init_logit: float = 1.2):
        super().__init__()
        self.block = block
        self.tag = str(tag)
        self.logit = nn.Parameter(torch.tensor(float(init_logit), dtype=torch.float32))
        self.register_buffer("cost", torch.tensor(float(cost), dtype=torch.float32))

    @torch.no_grad()
    def is_active(self) -> bool:
        return bool(stretched_sigmoid(self.logit).item() >= 0.5)

    def soft_gate(self) -> torch.Tensor:
        return stretched_sigmoid(self.logit)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g_ste, _ = ste_binary_gate(self.logit)
        g = g_ste.to(dtype=x.dtype)
        if not self.training and g_ste.item() < 0.5:
            return x
        y = self.block(x)
        return x + g * (y - x)


class AutoPathHRModule(nn.Module):
    """Wraps a pretrained `_HighResolutionModule` with joint learnable Node & Path STE gates.

    On `switch_to_deploy()` (invoked automatically by Ultralytics `model.fuse()`):
      1. Physically deletes every inactive `AutoNodeBlock` and unwraps surviving blocks.
      2. Physically deletes (`= None`) every inactive `fuse_layers[i][j]` path.
      3. Fuses Conv+BN inside all surviving blocks & paths and compiles a flat `_deploy_edges`
         tuple so inference runs with ZERO gate overhead and ZERO dead-edge checks.
    """

    def __init__(
        self,
        hr_mod: _HighResolutionModule,
        channels: Sequence[int],
        grid_hw: Sequence[Tuple[int, int]],
        stage_tag: str,
        init_logit: float = 1.2,
    ):
        super().__init__()
        self.num_branches = int(hr_mod.num_branches)
        self.stage_tag = str(stage_tag)
        self.deployed = False
        self.relu = nn.ReLU(inplace=True)

        # Wrap every shape-preserving residual block inside every branch as a learnable AutoNodeBlock
        wrapped_branches = []
        for b_idx, br in enumerate(hr_mod.branches):
            c_b = int(channels[b_idx])
            hw_b = grid_hw[b_idx]
            new_blks = []
            for k_idx, blk in enumerate(br):
                cost = _estimate_block_cost(blk, c_b, hw_b)
                new_blks.append(AutoNodeBlock(blk, cost=cost, tag=f"{stage_tag}.b{b_idx}.k{k_idx}", init_logit=init_logit))
            wrapped_branches.append(nn.Sequential(*new_blks))
        self.branches = nn.ModuleList(wrapped_branches)

        # Keep original pretrained fuse_layers and attach learnable scalar logit + cost to every non-null edge
        self.fuse_layers = hr_mod.fuse_layers
        edges: List[Tuple[int, int]] = []
        edge_costs: List[float] = []
        if self.num_branches > 1:
            for i in range(self.num_branches):
                for j in range(self.num_branches):
                    op = self.fuse_layers[i][j]
                    if i != j and op is not None:
                        edges.append((i, j))
                        edge_costs.append(_estimate_edge_cost(op, int(channels[j]), int(channels[i]), grid_hw[j], grid_hw[i]))

        self.edges: Tuple[Tuple[int, int], ...] = tuple(edges)
        if edges:
            self.edge_logits: Optional[nn.Parameter] = nn.Parameter(
                torch.full((len(edges),), float(init_logit), dtype=torch.float32)
            )
            self.register_buffer("edge_costs", torch.tensor(edge_costs, dtype=torch.float32))
        else:
            self.edge_logits = None
            self.register_buffer("edge_costs", torch.zeros(0, dtype=torch.float32))

        self._deploy_edges: Tuple[Tuple[int, int, bool], ...] = ()
        self._pruned_summary: Dict[str, object] = {}

    def switch_to_deploy(self) -> None:
        if self.deployed:
            return
        self.eval()

        # 1. Physically prune dead nodes & unwrap live nodes back to raw pretrained blocks
        kept_nodes: List[str] = []
        dropped_nodes: List[str] = []
        for b_idx in range(len(self.branches)):
            live_blocks: List[nn.Module] = []
            for blk in self.branches[b_idx]:
                if isinstance(blk, AutoNodeBlock):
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

        # 2. Physically prune dead cross-scale fusion paths & fuse Conv+BN on live paths
        kept_edges: List[Tuple[int, int]] = []
        dropped_edges: List[Tuple[int, int]] = []
        deploy_edges: List[Tuple[int, int, bool]] = []
        if self.edge_logits is not None and len(self.edges) > 0:
            with torch.no_grad():
                active_mask = (stretched_sigmoid(self.edge_logits) >= 0.5).cpu().tolist()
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

        # Training / pre-deploy path with exact binary STE gates
        if self.edge_logits is None or len(self.edges) == 0:
            return feats
        g_ste, _ = ste_binary_gate(self.edge_logits)
        outs = list(feats)
        touched = [False] * self.num_branches
        for idx, (i, j) in enumerate(self.edges):
            op = self.fuse_layers[i][j]
            if op is None:
                continue
            if not self.training and g_ste[idx].item() < 0.5:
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


def _wrap_hrnet_with_autopath(
    backbone: BaseHRNetV2W18,
    *,
    init_logit: float = 1.2,
    target_cost_ratio: float = 0.65,
    lambda_target: float = 0.35,
    lambda_l1: float = 0.015,
) -> None:
    """In-place wraps `layer1[1:]` and `stage2/3/4` of an already-pretrained HRNet/Exp32 backbone."""
    backbone.autopath_target_ratio = float(target_cost_ratio)
    backbone.autopath_lambda_target = float(lambda_target)
    backbone.autopath_lambda_l1 = float(lambda_l1)
    backbone.autopath_deployed = False

    # 1. Wrap Layer1 blocks [1..N-1] (keep layer1[0] fixed because it projects 64 -> 256)
    if len(backbone.layer1) > 1:
        new_l1: List[nn.Module] = [backbone.layer1[0]]
        for k in range(1, len(backbone.layer1)):
            blk = backbone.layer1[k]
            cost = _estimate_block_cost(blk, 256, (160, 160))
            new_l1.append(AutoNodeBlock(blk, cost=cost, tag=f"layer1.k{k}", init_logit=init_logit))
        backbone.layer1 = nn.Sequential(*new_l1)

    # 2. Wrap Stage2 (P2=160, P3=80)
    s2_mods = []
    for idx, mod in enumerate(backbone.stage2):
        if isinstance(mod, _HighResolutionModule):
            s2_mods.append(AutoPathHRModule(mod, (18, 36), ((160, 160), (80, 80)), f"stage2.m{idx}", init_logit=init_logit))
        else:
            s2_mods.append(mod)
    backbone.stage2 = nn.Sequential(*s2_mods)

    # 3. Wrap Stage3 (P2=160, P3=80, P4=40)
    s3_mods = []
    for idx, mod in enumerate(backbone.stage3):
        if isinstance(mod, _HighResolutionModule):
            s3_mods.append(
                AutoPathHRModule(mod, (18, 36, 72), ((160, 160), (80, 80), (40, 40)), f"stage3.m{idx}", init_logit=init_logit)
            )
        else:
            s3_mods.append(mod)
    backbone.stage3 = nn.Sequential(*s3_mods)

    # 4. Wrap Stage4 (3-branch [36,72,144] for Exp32 or 4-branch [18,36,72,144] for HRNetV2-W18)
    if backbone.prune_stage4_p2:
        s4_ch, s4_hw = (36, 72, 144), ((80, 80), (40, 40), (20, 20))
    else:
        s4_ch, s4_hw = (18, 36, 72, 144), ((160, 160), (80, 80), (40, 40), (20, 20))
    s4_mods = []
    for idx, mod in enumerate(backbone.stage4):
        if isinstance(mod, _HighResolutionModule):
            s4_mods.append(AutoPathHRModule(mod, s4_ch, s4_hw, f"stage4.m{idx}", init_logit=init_logit))
        else:
            s4_mods.append(mod)
    backbone.stage4 = nn.Sequential(*s4_mods)


def _deploy_autopath_layer1(backbone: BaseHRNetV2W18) -> Tuple[List[str], List[str]]:
    kept, dropped = [], []
    live_l1: List[nn.Module] = []
    for blk in backbone.layer1:
        if isinstance(blk, AutoNodeBlock):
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


class AutoPathExp32(HRNetRepStarFast):
    """Upgraded L2 (`AutoPath-L2`) on exact `HRNetRepStarFast` (`Exp32`) backbone."""

    def __init__(
        self,
        pretrained: bool = True,
        target_cost_ratio: float = 0.68,
        lambda_target: float = 0.35,
        lambda_l1: float = 0.015,
        init_logit: float = 1.2,
        pretrained_path: Optional[str] = None,
    ):
        super().__init__(pretrained=pretrained, pretrained_path=pretrained_path)
        _wrap_hrnet_with_autopath(
            self,
            init_logit=init_logit,
            target_cost_ratio=target_cost_ratio,
            lambda_target=lambda_target,
            lambda_l1=lambda_l1,
        )
        self._l1_pruned_summary: Dict[str, List[str]] = {}

    def switch_to_deploy(self) -> None:
        if not self.autopath_deployed:
            self.eval()
            kept, dropped = _deploy_autopath_layer1(self)
            self._l1_pruned_summary = {"kept_nodes": kept, "dropped_nodes": dropped}
            self.autopath_deployed = True
        super().switch_to_deploy()


class AutoPathHRNet(BaseHRNetV2W18):
    """Upgraded L2 (`AutoPath-L2`) on exact official `BaseHRNetV2W18` (`HRNet`) backbone."""

    def __init__(
        self,
        pretrained: bool = True,
        target_cost_ratio: float = 0.58,
        lambda_target: float = 0.35,
        lambda_l1: float = 0.015,
        init_logit: float = 1.2,
        pretrained_path: Optional[str] = None,
    ):
        super().__init__(pretrained=pretrained, pretrained_path=pretrained_path)
        _wrap_hrnet_with_autopath(
            self,
            init_logit=init_logit,
            target_cost_ratio=target_cost_ratio,
            lambda_target=lambda_target,
            lambda_l1=lambda_l1,
        )
        self._l1_pruned_summary: Dict[str, List[str]] = {}

    def switch_to_deploy(self) -> None:
        if not self.autopath_deployed:
            self.eval()
            kept, dropped = _deploy_autopath_layer1(self)
            self._l1_pruned_summary = {"kept_nodes": kept, "dropped_nodes": dropped}
            self.autopath_deployed = True
        super().switch_to_deploy()


def compute_autopath_loss(model: nn.Module, epoch: int = 0, warmup_start: int = 5, warmup_end: int = 25) -> Optional[torch.Tensor]:
    """Compute cosine-ramped hardware-aware self-learning sparsity loss across all AutoNode & AutoPath gates."""
    target_ratio = 0.65
    lam_target = 0.35
    lam_l1 = 0.015
    for m in model.modules():
        if hasattr(m, "autopath_target_ratio"):
            target_ratio = float(m.autopath_target_ratio)
            lam_target = float(m.autopath_lambda_target)
            lam_l1 = float(m.autopath_lambda_l1)
            break

    weighted_active: List[torch.Tensor] = []
    total_cost = 0.0
    for m in model.modules():
        if isinstance(m, AutoNodeBlock):
            c = m.cost
            weighted_active.append(c * m.soft_gate())
            total_cost += float(c.item())
        elif isinstance(m, AutoPathHRModule) and m.edge_logits is not None and len(m.edges) > 0:
            g_soft = stretched_sigmoid(m.edge_logits)
            weighted_active.append((m.edge_costs * g_soft).sum())
            total_cost += float(m.edge_costs.sum().item())

    if not weighted_active or total_cost <= 0.0:
        return None

    active_cost_ratio = torch.stack(weighted_active).sum() / total_cost
    if epoch < warmup_start:
        ramp = 0.0
    elif epoch >= warmup_end:
        ramp = 1.0
    else:
        ramp = float(epoch - warmup_start) / float(max(1, warmup_end - warmup_start))

    if ramp <= 0.0:
        return active_cost_ratio * 0.0

    excess = F.relu(active_cost_ratio - target_ratio)
    return ramp * (lam_target * (excess ** 2) + lam_l1 * active_cost_ratio)


@torch.no_grad()
def collect_autopath_stats(model: nn.Module) -> Dict[str, object]:
    """Collect active/pruned counts, compute ratio, and full node/path topology for logging & paper tables."""
    nodes_total = 0
    nodes_active = 0
    edges_total = 0
    edges_active = 0
    cost_total = 0.0
    cost_active = 0.0
    kept_nodes: List[str] = []
    dropped_nodes: List[str] = []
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
        if isinstance(m, AutoNodeBlock):
            nodes_total += 1
            c = float(m.cost.item())
            cost_total += c
            if m.is_active():
                nodes_active += 1
                cost_active += c
                kept_nodes.append(m.tag)
            else:
                dropped_nodes.append(m.tag)
        elif isinstance(m, AutoPathHRModule):
            if m.deployed:
                s = m._pruned_summary
                kn = list(s.get("kept_nodes", []))
                dn = list(s.get("dropped_nodes", []))
                ke = list(s.get("kept_edges", []))
                de = list(s.get("dropped_edges", []))
                nodes_total += len(kn) + len(dn)
                nodes_active += len(kn)
                edges_total += len(ke) + len(de)
                edges_active += len(ke)
                kept_nodes.extend(kn)
                dropped_nodes.extend(dn)
                stage_edges[m.stage_tag] = {"kept_edges": ke, "dropped_edges": de}
            elif m.edge_logits is not None and len(m.edges) > 0:
                mask = (stretched_sigmoid(m.edge_logits) >= 0.5).cpu().tolist()
                costs = m.edge_costs.cpu().tolist()
                ke, de = [], []
                for e, keep, c in zip(m.edges, mask, costs):
                    edges_total += 1
                    cost_total += float(c)
                    if keep:
                        edges_active += 1
                        cost_active += float(c)
                        ke.append(list(e))
                    else:
                        de.append(list(e))
                stage_edges[m.stage_tag] = {"kept_edges": ke, "dropped_edges": de}

    return {
        "nodes_active": nodes_active,
        "nodes_total": nodes_total,
        "edges_active": edges_active,
        "edges_total": edges_total,
        "active_cost_ratio": (cost_active / cost_total) if cost_total > 0 else 0.0,
        "kept_nodes": kept_nodes,
        "dropped_nodes": dropped_nodes,
        "stage_edges": stage_edges,
    }


def register_autopath_backbones() -> None:
    """Dynamically register `AutoPathExp32` and `AutoPathHRNet` into Ultralytics namespace if needed."""
    import ultralytics.nn.tasks as tasks_mod

    tasks_mod.AutoPathExp32 = AutoPathExp32
    tasks_mod.AutoPathHRNet = AutoPathHRNet
