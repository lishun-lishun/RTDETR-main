# -*- coding: utf-8 -*-
"""
On-Demand Cross-Stage High-Resolution Backbone (`HRNetOnDemandExp32`: Variants `OD1` - `OD6`):
  - `OD1` (`ZeroEdge_Control`)      : Drops 16 intra-stage fusion edges in Stage-3/4 (stage-end fusion only).
  - `OD2` (`ODBus_ChannelHub`)      : Innovation A — Replaces all 24 Stage-3/4 pairwise edges with 2 `OnDemandLatentBus` hubs.
  - `OD3` (`ODMemory_EarlyExitP2`)  : Innovation B — Freezes `P2 (160x160)` after Stage-2 into a Detail Memory Bank
                                      + spatial `OnDemandDualFetcher` on `P3`, dropping all 12 Stage-3 `P2` blocks.
  - `OD4` (`ODPruneRep_SparseGate`) : Innovation C — Stretched hard-sigmoid self-scoring edge gates on all 26 edges
                                      with L1 sparsity loss and physical zero-edge deletion at `switch_to_deploy()`.
  - `OD5` (`Unified_OD_HRNet`)      : Combined `A + B` (`OD-Bus` + `OD-Memory` early-exit `P2` cache & spatial fetcher).
  - `OD6` (`Turbo_OD_HRNet`)        : `OD5` + 2-block pretrained `Layer1` (`160x160` bottleneck halved for max FPS).

100% Unbroken Pretrained Weight Continuity:
  Calls `HRNetRepStarFast.__init__(pretrained=True)` first, then reorganizes the already-loaded pretrained
  residual blocks in-place so every retained conv/BN preserves exact ImageNet-1K `hrnetv2_w18` weights!
"""

from __future__ import annotations

import copy
from typing import Dict, List, Optional

import torch
import torch.nn as nn

from ultralytics.nn.modules.exp28_plus import HRNetRepStarFast
from ultralytics.nn.modules.hrnet_lite_suite import _HighResolutionModule
from .ondemand_ops import (
    OnDemandDualFetcher,
    OnDemandLatentBus,
    SparseGateHRModule,
    SubBranchHRModule,
)

VALID_OD_VARIANTS = ("OD1", "OD2", "OD3", "OD4", "OD5", "OD6")


def _deploy_stream_list(streams: Optional[nn.ModuleList]) -> None:
    if streams is None:
        return
    for seq in streams:
        for sub in seq.modules():
            if sub is not seq and hasattr(sub, "switch_to_deploy") and callable(sub.switch_to_deploy):
                sub.switch_to_deploy()


class HRNetOnDemandExp32(HRNetRepStarFast):
    """On-Demand Cross-Stage `HRNetRepStarFast` Backbone (`OD1` through `OD6`)."""

    def __init__(self, pretrained: bool = True, variant: str = "OD5", pretrained_path: Optional[str] = None):
        if variant not in VALID_OD_VARIANTS:
            raise ValueError(f"Unknown HRNetOnDemandExp32 variant `{variant}`; expected one of {VALID_OD_VARIANTS}")
        super().__init__(pretrained=pretrained, pretrained_path=pretrained_path)
        self.variant = str(variant)
        self.od_deployed = False

        self.s3_stream: Optional[nn.ModuleList] = None
        self.s3_tail: Optional[nn.Module] = None
        self.s3_bus: Optional[OnDemandLatentBus] = None
        self.s4_stream: Optional[nn.ModuleList] = None
        self.s4_tail: Optional[nn.Module] = None
        self.s4_bus: Optional[OnDemandLatentBus] = None
        self.dual_fetcher: Optional[OnDemandDualFetcher] = None

        if self.variant == "OD1":
            # Ablation control: remove 12 intra-stage edges in Stage-3[0..2] and 4 edges in Stage-4[0]
            self.s3_stream = nn.ModuleList(
                [nn.Sequential(*[blk for m in self.stage3[:-1] for blk in m.branches[b]]) for b in range(3)]
            )
            self.s3_tail = self.stage3[-1]
            self.stage3 = nn.Sequential()

            self.s4_stream = nn.ModuleList([nn.Sequential(*list(self.stage4[0].branches[b])) for b in range(3)])
            self.s4_tail = self.stage4[-1]
            self.stage4 = nn.Sequential()

        elif self.variant == "OD2":
            # Innovation A (`OD-Bus`): 0 pairwise edges in Stage-3 & Stage-4; 2 stage-boundary On-Demand Latent Buses
            self.s3_stream = nn.ModuleList(
                [nn.Sequential(*[blk for m in self.stage3 for blk in m.branches[b]]) for b in range(3)]
            )
            self.s3_bus = OnDemandLatentBus([18, 36, 72], bus_dim=48, anchor_idx=1)
            self.stage3 = nn.Sequential()

            self.s4_stream = nn.ModuleList(
                [nn.Sequential(*[blk for m in self.stage4 for blk in m.branches[b]]) for b in range(3)]
            )
            self.s4_bus = OnDemandLatentBus([36, 72, 144], bus_dim=64, anchor_idx=1)
            self.stage4 = nn.Sequential()

        elif self.variant == "OD3":
            # Innovation B (`OD-Memory`): early-exit P2 after Stage-2 + 2-branch [P3, P4] Stage-3 + Spatial Dual Fetcher
            self.stage3 = nn.Sequential(
                *[SubBranchHRModule(m, keep_fusion=True) for m in self.stage3 if isinstance(m, _HighResolutionModule)]
            )
            self.p2_fold_to_p3 = None
            self.dual_fetcher = OnDemandDualFetcher(c_p2=18, c_p3=36, c_p4=72)

        elif self.variant == "OD4":
            # Innovation C (`OD-PruneRep`): learnable stretched hard-sigmoid edge gates across all 26 edges
            self.stage2 = nn.Sequential(
                *[
                    SparseGateHRModule(m, f"s2_m{idx}", sparsity_lambda=0.004)
                    for idx, m in enumerate(self.stage2)
                    if isinstance(m, _HighResolutionModule)
                ]
            )
            self.stage3 = nn.Sequential(
                *[
                    SparseGateHRModule(m, f"s3_m{idx}", sparsity_lambda=0.004)
                    for idx, m in enumerate(self.stage3)
                    if isinstance(m, _HighResolutionModule)
                ]
            )
            self.stage4 = nn.Sequential(
                *[
                    SparseGateHRModule(m, f"s4_m{idx}", sparsity_lambda=0.004)
                    for idx, m in enumerate(self.stage4)
                    if isinstance(m, _HighResolutionModule)
                ]
            )

        elif self.variant in ("OD5", "OD6"):
            # Combined `A + B` (`OD-Bus` + `OD-Memory`), plus 2-block pretrained Layer1 in `OD6`
            if self.variant == "OD6":
                self.layer1 = nn.Sequential(self.layer1[0], self.layer1[1])

            # Early-exit P2 after Stage-2 -> Stage-3 runs uninterrupted 2-branch [P3(36), P4(72)] streams + OD-Bus
            self.s3_stream = nn.ModuleList(
                [
                    nn.Sequential(*[blk for m in self.stage3 for blk in m.branches[1]]),
                    nn.Sequential(*[blk for m in self.stage3 for blk in m.branches[2]]),
                ]
            )
            self.s3_bus = OnDemandLatentBus([36, 72], bus_dim=48, anchor_idx=0)
            self.stage3 = nn.Sequential()

            self.p2_fold_to_p3 = None
            self.dual_fetcher = OnDemandDualFetcher(c_p2=18, c_p3=36, c_p4=72)

            # Stage-4 runs uninterrupted 3-branch [P3(36), P4(72), P5(144)] streams + OD-Bus
            self.s4_stream = nn.ModuleList(
                [nn.Sequential(*[blk for m in self.stage4 for blk in m.branches[b]]) for b in range(3)]
            )
            self.s4_bus = OnDemandLatentBus([36, 72, 144], bus_dim=64, anchor_idx=1)
            self.stage4 = nn.Sequential()

        self.out_channels = [36, 72, 144]
        self.out_strides = [8, 16, 32]

    def get_edge_importance_report(self) -> Dict[str, object]:
        """Exports learned edge gate scores & pruning statistics (specifically informative for `OD4`)."""
        scores: Dict[str, float] = {}
        for stage in (self.stage2, self.stage3, self.stage4):
            for mod in stage:
                if isinstance(mod, SparseGateHRModule):
                    scores.update(mod.get_edge_scores())
        total = len(scores)
        pruned = sum(1 for v in scores.values() if v <= 0.0)
        low_01 = sum(1 for v in scores.values() if v < 0.10)
        return {
            "variant": self.variant,
            "total_edges": total,
            "exact_zero_pruned_edges": pruned,
            "below_0p10_edges": low_01,
            "edge_scores": scores,
        }

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        if self.od_deployed:
            return
        super().switch_to_deploy()
        _deploy_stream_list(self.s3_stream)
        _deploy_stream_list(self.s4_stream)
        for mod in (self.s3_tail, self.s3_bus, self.s4_tail, self.s4_bus, self.dual_fetcher):
            if mod is not None and hasattr(mod, "switch_to_deploy"):
                mod.switch_to_deploy()
        for p in self.parameters():
            if p.is_leaf:
                p.requires_grad_(False)
        self.od_deployed = True

    def fuse(self) -> "HRNetOnDemandExp32":
        self.switch_to_deploy()
        return self

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        if self.stem_fused:
            x = self.relu(self.conv2(self.relu(self.conv1(x))))
        else:
            x = self.relu(self.bn1(self.conv1(x)))
            x = self.relu(self.bn2(self.conv2(x)))
        x = self.layer1(x)

        # Stage-2 (`[P2 @ 160x160, P3 @ 80x80]`)
        s2_feats = self.stage2([self.transition1[0](x), self.transition1[1](x)])

        if self.variant == "OD1":
            s3_in = [s2_feats[0], s2_feats[1], self.transition2[2](s2_feats[1])]
            s3_mid = [seq(f) for seq, f in zip(self.s3_stream, s3_in)]
            s3_out = self.s3_tail(s3_mid)
            p3_in = self.p2_fold_to_p3(s3_out[0], s3_out[1])
            p4_in = s3_out[2]
            p5_in = self.transition3[3](p4_in)
            s4_mid = [seq(f) for seq, f in zip(self.s4_stream, [p3_in, p4_in, p5_in])]
            return self.s4_tail(s4_mid)

        if self.variant == "OD2":
            s3_in = [s2_feats[0], s2_feats[1], self.transition2[2](s2_feats[1])]
            s3_mid = [seq(f) for seq, f in zip(self.s3_stream, s3_in)]
            s3_out = self.s3_bus(s3_mid)
            p3_in = self.p2_fold_to_p3(s3_out[0], s3_out[1])
            p4_in = s3_out[2]
            p5_in = self.transition3[3](p4_in)
            s4_mid = [seq(f) for seq, f in zip(self.s4_stream, [p3_in, p4_in, p5_in])]
            return self.s4_bus(s4_mid)

        if self.variant == "OD3":
            p2_memory = s2_feats[0]  # Early-exit frozen High-Res Detail Memory Bank
            s3_in_2b = [s2_feats[1], self.transition2[2](s2_feats[1])]
            p3_s3, p4_s3 = self.stage3(s3_in_2b)
            p3_in = self.dual_fetcher(p2_memory, p3_s3, p4_s3)
            p5_in = self.transition3[3](p4_s3)
            return self.stage4([p3_in, p4_s3, p5_in])

        if self.variant == "OD4":
            s3_in = [s2_feats[0], s2_feats[1], self.transition2[2](s2_feats[1])]
            s3_out = self.stage3(s3_in)
            p3_in = self.p2_fold_to_p3(s3_out[0], s3_out[1])
            p4_in = s3_out[2]
            p5_in = self.transition3[3](p4_in)
            return self.stage4([p3_in, p4_in, p5_in])

        # `OD5` & `OD6`: Early-Exit P2 Detail Memory + Stage-3 OD-Bus + Dual Spatial Fetcher + Stage-4 OD-Bus
        p2_memory = s2_feats[0]
        s3_in_2b = [s2_feats[1], self.transition2[2](s2_feats[1])]
        s3_mid = [seq(f) for seq, f in zip(self.s3_stream, s3_in_2b)]
        p3_s3, p4_s3 = self.s3_bus(s3_mid)
        p3_in = self.dual_fetcher(p2_memory, p3_s3, p4_s3)
        p5_in = self.transition3[3](p4_s3)
        s4_mid = [seq(f) for seq, f in zip(self.s4_stream, [p3_in, p4_s3, p5_in])]
        return self.s4_bus(s4_mid)


def register_ondemand_backbone() -> None:
    """
    Non-invasively registers `HRNetOnDemandExp32` into `ultralytics.nn.tasks` in memory
    (0 bytes modified in `ultralytics/`). Coexists cleanly with `Exp32_Spatial_Backbone`.
    """
    import ultralytics.nn.tasks as tasks_mod

    setattr(tasks_mod, "HRNetOnDemandExp32", HRNetOnDemandExp32)
    if getattr(tasks_mod, "_exp32_ondemand_backbone_registered", False):
        return

    prev_parse_model = tasks_mod.parse_model
    orig_hrnet_cls = tasks_mod.HRNetRepStarFast

    def _wrapped_parse_model(d, ch, verbose=True):
        bb_list = d.get("backbone", [])
        if bb_list and isinstance(bb_list[0], list) and len(bb_list[0]) >= 4:
            mod_name = bb_list[0][2]
            cls_name = mod_name if isinstance(mod_name, str) else getattr(mod_name, "__name__", "")
            if cls_name == "HRNetOnDemandExp32":
                raw_args = list(bb_list[0][3])
                bb_instance = HRNetOnDemandExp32(*raw_args)
                out_ch = list(bb_instance.out_channels)

                class _ZeroCostChannelStub(nn.Module):
                    def __init__(self, *_a, **_kw):
                        super().__init__()
                        self.out_channels = out_ch

                    def forward(self, x):
                        return [x, x, x]

                d_patched = copy.deepcopy(d)
                d_patched["backbone"][0] = [bb_list[0][0], bb_list[0][1], "HRNetRepStarFast", []]
                tasks_mod.HRNetRepStarFast = _ZeroCostChannelStub
                try:
                    seq, savelist = prev_parse_model(d_patched, ch, verbose=False)
                finally:
                    tasks_mod.HRNetRepStarFast = orig_hrnet_cls

                full_type = f"{HRNetOnDemandExp32.__module__}.{HRNetOnDemandExp32.__name__}"
                bb_instance.np = sum(p.numel() for p in bb_instance.parameters())
                bb_instance.i = 0
                bb_instance.f = bb_list[0][0]
                bb_instance.type = full_type
                seq[0] = bb_instance

                if verbose:
                    from ultralytics.utils import LOGGER

                    LOGGER.info(f"\n{'':>3}{'from':>20}{'n':>3}{'params':>10}  {'module':<45}{'arguments':<30}")
                    for idx, layer in enumerate(seq):
                        LOGGER.info(
                            f"{idx:>3}{str(layer.f):>20}{1:>3}{layer.np:10.0f}  {layer.type:<45}{str(raw_args if idx == 0 else ''):<30}"
                        )
                return seq, savelist

        return prev_parse_model(d, ch, verbose=verbose)

    tasks_mod.parse_model = _wrapped_parse_model
    tasks_mod._exp32_ondemand_backbone_registered = True


register_ondemand_backbone()
