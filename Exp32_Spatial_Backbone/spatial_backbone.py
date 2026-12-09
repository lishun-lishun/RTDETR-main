# -*- coding: utf-8 -*-
"""
Spatial-Fidelity Exp32 Backbone (`HRNetSpatialExp32`: Variants B1-B9) with Non-Invasive Runtime Registration:
  - Inherits directly from the repository's `HRNetRepStarFast` (`ultralytics.nn.modules.exp28_plus`),
    preserving 100% of Stage 1-4 depths, `RepStarFastBlock`, ImageNet-1K `hrnetv2_w18` initialization, and sparse fusion.
  - Dynamically hooks `ultralytics.nn.tasks.parse_model` in memory (0 bytes modified in `ultralytics/`).
  - Checkpoints (`best.pt` / `last.pt`) automatically trigger registration on `torch.load`.
"""

from __future__ import annotations

import copy
from typing import List, Optional

import torch
from torch import nn

from ultralytics.nn.modules.exp28_plus import HRNetRepStarFast
from .spatial_ops import (
    PhaseRepDown,
    SpatialPreservingStem,
    fuse_conv_bn_running,
    haar_from_phases,
    phase_code,
    phases,
)

# Each tuple: (bypass_mode, use_sps, stem_rep, fuse_rep)
SPECS = {
    "B1": ("haar", False, False, False),       # SIPT-Haar72: Stage3 P2 Haar 72ch passthrough -> P3=108ch
    "B2": ("phase", False, False, False),      # SIPT-Phase72: Stage3 P2 PixelUnshuffle(2) 72ch passthrough -> P3=108ch
    "B3": ("learned", False, False, False),    # Learned108 width control (not trained by default)
    "B4": ("none", True, False, False),        # SPS: PixelUnshuffle(4) 48-phase + 16-context Stem
    "B5": ("none", False, True, False),        # SPRD-Stem2: PhaseRepDown on Stem conv2 (3x3/s2)
    "B6": ("none", False, False, True),        # SPRD-Fusion: PhaseRepDown on 5 Stage2/3 P2->P3 fusion edges
    "B7": ("haar", True, False, False),        # Combined SIPT-Haar72 + SPS (B1 + B4)
    "B8": ("haar", False, True, True),         # Combined SIPT-Haar72 + SPRD Stem2 & Fusion (B1 + B5 + B6)
    "B9": ("none", False, False, False),       # SPRD-Transition1: PhaseRepDown on Stage1->Stage2 P3 creation (256->36)
}


class HRNetSpatialExp32(HRNetRepStarFast):
    """Spatial-Fidelity `HRNetRepStarFast` variant (`B1` through `B9`)."""

    def __init__(self, pretrained: bool = True, variant: str = "B1", pretrained_path: Optional[str] = None):
        if variant not in SPECS:
            raise ValueError(f"Unknown HRNetSpatialExp32 variant `{variant}`; expected one of {sorted(SPECS)}")
        super().__init__(pretrained=pretrained, pretrained_path=pretrained_path)
        self.variant = str(variant)
        self.bypass, self.use_sps, self.stem_rep, self.fuse_rep = SPECS[self.variant]
        self.spatial_deployed = False

        if self.use_sps:
            self.sps = SpatialPreservingStem()
            del self.conv1, self.bn1, self.conv2, self.bn2
        elif self.stem_rep:
            self.conv2 = PhaseRepDown(self.conv2, self.bn2)
            self.bn2 = nn.Identity()

        if self.fuse_rep:
            # Stage 2 (1 module) + Stage 3 (4 modules) = 5 P2->P3 down-fusion edges total.
            for stage in (self.stage2, self.stage3):
                for mod in stage:
                    seq = mod.fuse_layers[1][0]
                    inner = seq[0]
                    mod.fuse_layers[1][0] = nn.Sequential(PhaseRepDown(inner[0], inner[1]))

        if self.variant == "B9":
            inner = self.transition1[1][0]
            self.transition1[1] = nn.Sequential(PhaseRepDown(inner[0], inner[1]), inner[2])

        if self.bypass == "learned":
            self.capacity: nn.Module = nn.Sequential(
                nn.Conv2d(36, 72, kernel_size=1, bias=False),
                nn.BatchNorm2d(72),
            )

        self.out_channels = [108 if self.bypass != "none" else 36, 72, 144]
        self.out_strides = [8, 16, 32]

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        if self.use_sps:
            x = self.sps(x)
        elif self.stem_fused:
            x = self.relu(self.conv2(self.relu(self.conv1(x))))
        else:
            x = self.relu(self.bn2(self.conv2(self.relu(self.bn1(self.conv1(x))))))

        x = self.layer1(x)
        feats = self.stage2([self.transition1[0](x), self.transition1[1](x)])
        feats = self.stage3([feats[0], feats[1], self.transition2[2](feats[1])])

        if self.bypass in ("haar", "phase"):
            p = phases(feats[0])
            wave = haar_from_phases(p)
            if wave.shape[-2:] != feats[1].shape[-2:]:
                raise ValueError("Spatial bypass requires matched P2/P3 grid; use input divisible by 32")
            fold = self.p2_fold_to_p3
            with torch.autocast(device_type=feats[1].device.type, enabled=False):
                gain = torch.sigmoid(fold.u_alpha.float()).to(feats[1].dtype)
            p3 = fold.relu(feats[1] + gain * fold.fold_proj(wave))
            code = wave if self.bypass == "haar" else phase_code(p)
        else:
            p3 = self.p2_fold_to_p3(feats[0], feats[1])
            code = None

        out = list(self.stage4([p3, feats[2], self.transition3[3](feats[2])]))
        if self.bypass == "learned":
            code = self.capacity(out[0])
        if code is not None:
            out[0] = torch.cat([code, out[0]], dim=1)
        return out

    @staticmethod
    def _replace_rep(parent: nn.Module) -> None:
        for name, m in list(parent.named_children()):
            if isinstance(m, PhaseRepDown):
                m.switch_to_deploy()
                setattr(parent, name, m.conv)
            else:
                HRNetSpatialExp32._replace_rep(m)

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        if self.spatial_deployed:
            return
        # Fold all `PhaseRepDown` wrappers into standard `nn.Conv2d` before parent folds standard BNs.
        self._replace_rep(self)
        if self.use_sps:
            self.sps.switch_to_deploy()
        if self.bypass == "learned" and isinstance(self.capacity, nn.Sequential):
            self.capacity = fuse_conv_bn_running(self.capacity[0], self.capacity[1])
        super().switch_to_deploy()
        for p in self.parameters():
            if p.is_leaf:
                p.requires_grad_(False)
        self.spatial_deployed = True

    def fuse(self) -> "HRNetSpatialExp32":
        self.switch_to_deploy()
        return self


def register_spatial_backbone() -> None:
    """
    Non-invasively registers `HRNetSpatialExp32` and `HRNetRepStarFastFGBG` into `ultralytics.nn.tasks`
    in memory without modifying a single byte of `ultralytics/nn/tasks.py`.
    """
    import ultralytics.nn.tasks as tasks_mod
    from .fgbg_backbone import HRNetRepStarFastFGBG

    custom_classes = {
        "HRNetSpatialExp32": HRNetSpatialExp32,
        "HRNetRepStarFastFGBG": HRNetRepStarFastFGBG,
    }
    for cls_name, cls_obj in custom_classes.items():
        setattr(tasks_mod, cls_name, cls_obj)

    if getattr(tasks_mod, "_exp32_spatial_backbone_registered", False):
        return

    prev_parse_model = tasks_mod.parse_model
    orig_hrnet_cls = tasks_mod.HRNetRepStarFast

    def _wrapped_parse_model(d, ch, verbose=True):
        bb_list = d.get("backbone", [])
        if bb_list and isinstance(bb_list[0], list) and len(bb_list[0]) >= 4:
            mod_name = bb_list[0][2]
            cls_name = mod_name if isinstance(mod_name, str) else getattr(mod_name, "__name__", "")
            if cls_name in custom_classes:
                target_cls = custom_classes[cls_name]
                raw_args = list(bb_list[0][3])
                bb_instance = target_cls(*raw_args)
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

                full_type = f"{target_cls.__module__}.{target_cls.__name__}"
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
    tasks_mod._exp32_spatial_backbone_registered = True


# Auto-register on module import (including during `torch.load(best.pt)` unpickling!)
register_spatial_backbone()
