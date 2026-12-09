# -*- coding: utf-8 -*-
"""
8 Foreground-Background Anti-Confusion Backbone Variants (`HRNetRepStarFastFGBG`) for `Exp32_Spatial_Backbone`:
  - Inherits directly from `HRNetRepStarFast` (100% preserving ImageNet `hrnetv2_w18` weights,
    zero-init residual stability, and lossless `switch_to_deploy()`).
  - Non-invasively registered into `ultralytics.nn.tasks` in memory (0 bytes modified in `ultralytics/`).
  - Fixes two critical bugs from the raw package:
      1. `compute_fgbg_hard_sep_loss` now reads `batch.get("bboxes", batch.get("gt_bboxes", None))`
         because Ultralytics RT-DETR passes `bboxes` (fixing silent 0.0 loss in B7/B8!).
      2. All FGBG sub-modules use idempotent `self.fused` guards + `@torch.no_grad()` so calling
         `model.fuse()` before `.eval()` or twice in a row never breaks or drifts.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.modules.exp28_plus import HRNetRepStarFast
from ultralytics.nn.modules.hrnet_lite_suite import _HighResolutionModule, fuse_sequential_conv_bn
from .spatial_ops import fuse_conv_bn_running

VALID_FGBG_VARIANTS = (
    "B1_SemGateHaarFold",
    "B2_LocalSingularityHaar",
    "B3_CenterSurroundHR",
    "B4_TopDownSemSuppress",
    "B5_BgPrototypeSub",
    "B6_FreqOrientFilter",
    "B7_AuxHardBgSepLoss",
    "B8_UnifiedFGBG_Full",
)

_LAST_AUX_P3: Optional[torch.Tensor] = None
_ORIG_RTDETR_LOSS_FORWARD = None
_AUX_LOSS_PATCHED = False
_AUX_LOSS_CFG = {"weight": 0.10, "margin": 0.50, "cos_tau": 0.15, "topk": 64}


def _haar_dwt_4bands(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if x.shape[-2] % 2 != 0 or x.shape[-1] % 2 != 0:
        x = F.pad(x, (0, x.shape[-1] % 2, 0, x.shape[-2] % 2), mode="replicate")
    x00 = x[:, :, 0::2, 0::2]
    x01 = x[:, :, 0::2, 1::2]
    x10 = x[:, :, 1::2, 0::2]
    x11 = x[:, :, 1::2, 1::2]
    ll = 0.5 * (x00 + x01 + x10 + x11)
    lh = 0.5 * (x00 + x01 - x10 - x11)
    hl = 0.5 * (x00 - x01 + x10 - x11)
    hh = 0.5 * (x00 - x01 - x10 + x11)
    return ll, lh, hl, hh


def _fuse_seq_running(seq: Optional[nn.Module]) -> Optional[nn.Module]:
    """Fold every `(Conv2d, BatchNorm2d)` pair inside `nn.Sequential` using running BN stats."""
    if seq is None:
        return None
    if isinstance(seq, nn.Sequential):
        mods = list(seq.children())
        out_mods: List[nn.Module] = []
        i = 0
        while i < len(mods):
            m = mods[i]
            if isinstance(m, nn.Sequential):
                out_mods.append(_fuse_seq_running(m))
                i += 1
            elif isinstance(m, nn.Conv2d) and i + 1 < len(mods) and isinstance(mods[i + 1], nn.BatchNorm2d):
                out_mods.append(fuse_conv_bn_running(m, mods[i + 1]))
                i += 2
            else:
                out_mods.append(m)
                i += 1
        return out_mods[0] if len(out_mods) == 1 else nn.Sequential(*out_mods)
    return seq


# ---------------------------------------------------------------------------
# B1: Semantic-Guided Frequency-Spatial Selective Haar Folding
# ---------------------------------------------------------------------------
class SemGateHaarFoldTransition(nn.Module):
    def __init__(self, c_p2: int, c_p3: int, c_p4: int):
        super().__init__()
        self.low_proj: nn.Module = nn.Sequential(
            nn.Conv2d(c_p2, c_p3, 1, bias=False),
            nn.BatchNorm2d(c_p3),
        )
        self.high_proj: nn.Module = nn.Sequential(
            nn.Conv2d(c_p2 * 3, c_p3, 1, bias=False),
            nn.BatchNorm2d(c_p3),
        )
        self.sem_gate: nn.Module = nn.Sequential(
            nn.Conv2d(c_p3 + c_p4, max(c_p3 // 2, 16), 1, bias=False),
            nn.BatchNorm2d(max(c_p3 // 2, 16)),
            nn.ReLU(inplace=False),
            nn.Conv2d(max(c_p3 // 2, 16), 1, 1, bias=True),
        )
        nn.init.constant_(self.low_proj[1].weight, 0.0)
        nn.init.constant_(self.low_proj[1].bias, 0.0)
        nn.init.constant_(self.high_proj[1].weight, 0.0)
        nn.init.constant_(self.high_proj[1].bias, 0.0)
        self.u_low = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.u_high = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.relu = nn.ReLU(inplace=False)
        self.fused = False

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        if self.fused:
            return
        self.low_proj = _fuse_seq_running(self.low_proj)
        self.high_proj = _fuse_seq_running(self.high_proj)
        self.sem_gate = _fuse_seq_running(self.sem_gate)
        self.u_low.requires_grad_(False)
        self.u_high.requires_grad_(False)
        self.fused = True

    def forward(self, f_p2: torch.Tensor, f_p3: torch.Tensor, f_p4: Optional[torch.Tensor] = None) -> torch.Tensor:
        ll, lh, hl, hh = _haar_dwt_4bands(f_p2)
        fh = torch.cat([lh, hl, hh], dim=1)
        if ll.shape[-2:] != f_p3.shape[-2:]:
            ll = F.interpolate(ll, size=f_p3.shape[-2:], mode="nearest")
            fh = F.interpolate(fh, size=f_p3.shape[-2:], mode="nearest")
        if f_p4 is not None:
            p4_up = F.interpolate(f_p4, size=f_p3.shape[-2:], mode="nearest")
            gate_in = torch.cat([f_p3, p4_up], dim=1)
        else:
            gate_in = torch.cat([f_p3, f_p3.new_zeros(f_p3.shape[0], 72, f_p3.shape[2], f_p3.shape[3])], dim=1)
        mask = torch.sigmoid(self.sem_gate(gate_in))
        with torch.autocast(device_type=f_p3.device.type, enabled=False):
            g_l = torch.sigmoid(self.u_low.float()).to(f_p3.dtype)
            g_h = torch.sigmoid(self.u_high.float()).to(f_p3.dtype)
        return self.relu(f_p3 + g_l * self.low_proj(ll) + g_h * (mask * self.high_proj(fh)))


# ---------------------------------------------------------------------------
# B2: Local Singularity High-Frequency Haar Folding
# ---------------------------------------------------------------------------
class LocalSingularityHaarTransition(nn.Module):
    def __init__(self, c_p2: int, c_p3: int):
        super().__init__()
        self.low_proj: nn.Module = nn.Sequential(
            nn.Conv2d(c_p2, c_p3, 1, bias=False),
            nn.BatchNorm2d(c_p3),
        )
        self.high_proj: nn.Module = nn.Sequential(
            nn.Conv2d(c_p2 * 3, c_p3, 1, bias=False),
            nn.BatchNorm2d(c_p3),
        )
        self.sing_gate = nn.Conv2d(1, 1, kernel_size=1, bias=True)
        nn.init.constant_(self.low_proj[1].weight, 0.0)
        nn.init.constant_(self.low_proj[1].bias, 0.0)
        nn.init.constant_(self.high_proj[1].weight, 0.0)
        nn.init.constant_(self.high_proj[1].bias, 0.0)
        nn.init.constant_(self.sing_gate.weight, 1.0)
        nn.init.constant_(self.sing_gate.bias, 0.0)
        self.u_alpha = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.relu = nn.ReLU(inplace=False)
        self.fused = False

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        if self.fused:
            return
        self.low_proj = _fuse_seq_running(self.low_proj)
        self.high_proj = _fuse_seq_running(self.high_proj)
        self.u_alpha.requires_grad_(False)
        self.fused = True

    def forward(self, f_p2: torch.Tensor, f_p3: torch.Tensor, f_p4: Optional[torch.Tensor] = None) -> torch.Tensor:
        ll, lh, hl, hh = _haar_dwt_4bands(f_p2)
        fh = torch.cat([lh, hl, hh], dim=1)
        if ll.shape[-2:] != f_p3.shape[-2:]:
            ll = F.interpolate(ll, size=f_p3.shape[-2:], mode="nearest")
            fh = F.interpolate(fh, size=f_p3.shape[-2:], mode="nearest")
        eh = fh.abs().mean(dim=1, keepdim=True)
        sing = F.relu(eh - F.avg_pool2d(eh, kernel_size=5, stride=1, padding=2))
        mask = torch.sigmoid(self.sing_gate(sing))
        with torch.autocast(device_type=f_p3.device.type, enabled=False):
            gain = torch.sigmoid(self.u_alpha.float()).to(f_p3.dtype)
        return self.relu(f_p3 + gain * (self.low_proj(ll) + mask * self.high_proj(fh)))


# ---------------------------------------------------------------------------
# B3: Center-Surround Residual Background Suppressor for HR Branches
# ---------------------------------------------------------------------------
class CenterSurroundSuppressor(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.proj: nn.Module = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        nn.init.constant_(self.proj[1].weight, 0.0)
        nn.init.constant_(self.proj[1].bias, 0.0)
        self.scale = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.fused = False

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        if self.fused:
            return
        self.proj = _fuse_seq_running(self.proj)
        self.scale.requires_grad_(False)
        self.fused = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cs3 = x - F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
        cs7 = x - F.avg_pool2d(x, kernel_size=7, stride=1, padding=3)
        delta = self.proj(torch.cat([cs3, cs7], dim=1))
        with torch.autocast(device_type=x.device.type, enabled=False):
            g = torch.tanh(self.scale.float()).to(x.dtype)
        return x + g * delta


# ---------------------------------------------------------------------------
# B4: Top-Down Semantic Suppression + Gated Bottom-Up Fusion Wrapper
# ---------------------------------------------------------------------------
class GatedHRFuseWrapper(nn.Module):
    """Wraps an existing `_HighResolutionModule` to add zero-init semantic suppression gates."""

    def __init__(self, hr_mod: _HighResolutionModule, channels: List[int]):
        super().__init__()
        self.hr_mod = hr_mod
        self.num_branches = hr_mod.num_branches
        self.td_gates = nn.ModuleDict()
        self.bu_gates = nn.ModuleDict()
        self.fused = False
        for i in range(self.num_branches):
            for j in range(self.num_branches):
                if i == j or hr_mod.fuse_layers[i][j] is None:
                    continue
                key = f"{j}_to_{i}"
                c_i = channels[i]
                if j > i:
                    g = nn.Sequential(nn.Conv2d(c_i, 1, kernel_size=1, bias=True))
                    nn.init.constant_(g[0].weight, 0.0)
                    nn.init.constant_(g[0].bias, 0.0)
                    self.td_gates[key] = g
                else:
                    g = nn.Sequential(nn.Conv2d(c_i, 1, kernel_size=1, bias=True))
                    nn.init.constant_(g[0].weight, 0.0)
                    nn.init.constant_(g[0].bias, 0.0)
                    self.bu_gates[key] = g

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        if self.fused:
            return
        self.hr_mod.switch_to_deploy()
        self.fused = True

    def forward(self, x: List[torch.Tensor]) -> List[torch.Tensor]:
        feats = [branch(xi) for branch, xi in zip(self.hr_mod.branches, x)]
        if self.num_branches == 1:
            return feats

        fused: List[torch.Tensor] = []
        for i in range(self.num_branches):
            y = feats[i]
            h_i, w_i = y.shape[-2:]
            for j in range(self.num_branches):
                if i == j or self.hr_mod.fuse_layers[i][j] is None:
                    continue
                key = f"{j}_to_{i}"
                if j > i:
                    up = self.hr_mod.fuse_layers[i][j](feats[j])
                    up = F.interpolate(up, size=(h_i, w_i), mode="nearest")
                    mod = 1.0 + 0.5 * torch.tanh(self.td_gates[key](up))
                    y = y * mod + up
                else:
                    down = self.hr_mod.fuse_layers[i][j](feats[j])
                    gate = 0.5 + 0.5 * torch.sigmoid(self.bu_gates[key](down))
                    y = y + gate * down
            fused.append(self.hr_mod.relu(y))
        return fused


# ---------------------------------------------------------------------------
# B5: Global Background Prototype Orthogonal Subtraction
# ---------------------------------------------------------------------------
class BgPrototypeSubtractor(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.gate = nn.Conv2d(channels, 1, kernel_size=1, bias=True)
        nn.init.constant_(self.gate.weight, 0.0)
        nn.init.constant_(self.gate.bias, -2.0)
        self.gamma = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.fused = False

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        if self.fused:
            return
        self.gamma.requires_grad_(False)
        self.fused = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bg_proto = x.mean(dim=(2, 3), keepdim=True)
        norm_sq = (bg_proto * bg_proto).sum(dim=1, keepdim=True).clamp_min(1e-6)
        proj_coeff = (x * bg_proto).sum(dim=1, keepdim=True) / norm_sq
        bg_comp = proj_coeff * bg_proto
        sp_gate = torch.sigmoid(self.gate(x))
        with torch.autocast(device_type=x.device.type, enabled=False):
            g = torch.tanh(self.gamma.float()).to(x.dtype)
        return x - g * sp_gate * bg_comp


# ---------------------------------------------------------------------------
# B6: Anisotropic Directional Co-Occurrence Haar Folding
# ---------------------------------------------------------------------------
class FreqOrientHaarTransition(nn.Module):
    """Suppresses 1D line edges (buildings/trunks/wires) via |LH * HL|^0.5 co-occurrence."""

    def __init__(self, c_p2: int, c_p3: int):
        super().__init__()
        self.fold_proj: nn.Module = nn.Sequential(
            nn.Conv2d(c_p2 * 3, c_p3, kernel_size=1, bias=False),
            nn.BatchNorm2d(c_p3),
        )
        nn.init.constant_(self.fold_proj[1].weight, 0.0)
        nn.init.constant_(self.fold_proj[1].bias, 0.0)
        self.u_alpha = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.relu = nn.ReLU(inplace=False)
        self.fused = False

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        if self.fused:
            return
        self.fold_proj = _fuse_seq_running(self.fold_proj)
        self.u_alpha.requires_grad_(False)
        self.fused = True

    def forward(self, f_p2: torch.Tensor, f_p3: torch.Tensor, f_p4: Optional[torch.Tensor] = None) -> torch.Tensor:
        ll, lh, hl, hh = _haar_dwt_4bands(f_p2)
        co_hv = torch.sqrt((lh.abs() * hl.abs()) + 1e-6)
        wave = torch.cat([ll, co_hv, hh], dim=1)
        if wave.shape[-2:] != f_p3.shape[-2:]:
            wave = F.interpolate(wave, size=f_p3.shape[-2:], mode="nearest")
        with torch.autocast(device_type=f_p3.device.type, enabled=False):
            gain = torch.sigmoid(self.u_alpha.float()).to(f_p3.dtype)
        return self.relu(f_p3 + gain * self.fold_proj(wave))


# ---------------------------------------------------------------------------
# Unified FGBG Backbone Class for All 8 Schemes
# ---------------------------------------------------------------------------
class HRNetRepStarFastFGBG(HRNetRepStarFast):
    """Original Exp32 `HRNetRepStarFast` upgraded with one of 8 FGBG anti-confusion variants."""

    def __init__(
        self,
        pretrained: bool = True,
        variant: str = "B1_SemGateHaarFold",
        pretrained_path: Optional[str] = None,
    ):
        if variant not in VALID_FGBG_VARIANTS:
            raise ValueError(f"Unknown variant `{variant}`. Expected one of {VALID_FGBG_VARIANTS}")
        super().__init__(pretrained=pretrained, pretrained_path=pretrained_path)
        self.variant = str(variant)
        self.enable_aux_sep = self.variant in ("B7_AuxHardBgSepLoss", "B8_UnifiedFGBG_Full")
        self.fgbg_deployed = False

        if self.variant in ("B1_SemGateHaarFold", "B8_UnifiedFGBG_Full"):
            self.p2_fold_to_p3 = SemGateHaarFoldTransition(18, 36, 72)
        elif self.variant == "B2_LocalSingularityHaar":
            self.p2_fold_to_p3 = LocalSingularityHaarTransition(18, 36)
        elif self.variant == "B6_FreqOrientFilter":
            self.p2_fold_to_p3 = FreqOrientHaarTransition(18, 36)

        self.cs_s2_p2 = CenterSurroundSuppressor(18) if self.variant == "B3_CenterSurroundHR" else None
        self.cs_s2_p3 = CenterSurroundSuppressor(36) if self.variant == "B3_CenterSurroundHR" else None
        self.cs_s3_p2 = CenterSurroundSuppressor(18) if self.variant == "B3_CenterSurroundHR" else None
        self.cs_s3_p3 = CenterSurroundSuppressor(36) if self.variant == "B3_CenterSurroundHR" else None

        if self.variant == "B4_TopDownSemSuppress":
            self.stage3 = nn.Sequential(
                *[GatedHRFuseWrapper(m, [18, 36, 72]) if isinstance(m, _HighResolutionModule) else m for m in self.stage3]
            )
            self.stage4 = nn.Sequential(
                *[GatedHRFuseWrapper(m, [36, 72, 144]) if isinstance(m, _HighResolutionModule) else m for m in self.stage4]
            )

        if self.variant in ("B5_BgPrototypeSub", "B8_UnifiedFGBG_Full"):
            self.bg_sub = nn.ModuleList([BgPrototypeSubtractor(36), BgPrototypeSubtractor(72), BgPrototypeSubtractor(144)])
        else:
            self.bg_sub = None

        self.out_channels = [36, 72, 144]
        self.out_strides = [8, 16, 32]

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        if self.fgbg_deployed:
            return
        super().switch_to_deploy()
        for mod in (self.cs_s2_p2, self.cs_s2_p3, self.cs_s3_p2, self.cs_s3_p3):
            if mod is not None:
                mod.switch_to_deploy()
        if self.bg_sub is not None:
            for mod in self.bg_sub:
                mod.switch_to_deploy()
        for p in self.parameters():
            if p.is_leaf:
                p.requires_grad_(False)
        self.fgbg_deployed = True

    def fuse(self) -> "HRNetRepStarFastFGBG":
        self.switch_to_deploy()
        return self

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        global _LAST_AUX_P3
        if self.stem_fused:
            x = self.relu(self.conv2(self.relu(self.conv1(x))))
        else:
            x = self.relu(self.bn1(self.conv1(x)))
            x = self.relu(self.bn2(self.conv2(x)))
        x = self.layer1(x)

        feats = [self.transition1[0](x), self.transition1[1](x)]
        feats = self.stage2(feats)
        if self.cs_s2_p2 is not None:
            feats = [self.cs_s2_p2(feats[0]), self.cs_s2_p3(feats[1])]

        feats = [feats[0], feats[1], self.transition2[2](feats[1])]
        feats = self.stage3(feats)
        if self.cs_s3_p2 is not None:
            feats = [self.cs_s3_p2(feats[0]), self.cs_s3_p3(feats[1]), feats[2]]

        if isinstance(self.p2_fold_to_p3, (SemGateHaarFoldTransition, LocalSingularityHaarTransition, FreqOrientHaarTransition)):
            p3_enriched = self.p2_fold_to_p3(feats[0], feats[1], feats[2])
        else:
            p3_enriched = self.p2_fold_to_p3(feats[0], feats[1])

        p4_in = feats[2]
        p5_in = self.transition3[3](p4_in)
        outputs = self.stage4([p3_enriched, p4_in, p5_in])

        if self.bg_sub is not None:
            outputs = [sub(o) for sub, o in zip(self.bg_sub, outputs)]

        if self.training and self.enable_aux_sep:
            _LAST_AUX_P3 = outputs[0]
        else:
            _LAST_AUX_P3 = None
        return outputs


# ---------------------------------------------------------------------------
# B7 & B8: Train-Only Hard-Background Separation & Ranking Loss (0 Deploy Cost!)
# ---------------------------------------------------------------------------
def compute_fgbg_hard_sep_loss(
    feat_p3: torch.Tensor,
    batch: Dict[str, torch.Tensor],
    margin: float = 0.50,
    cos_tau: float = 0.15,
    topk: int = 64,
) -> torch.Tensor:
    """Enforces R_t > R_b_hard + margin and cos(z_t, z_b_hard) < cos_tau on Backbone P3."""
    b, c, h, w = feat_p3.shape
    feat = feat_p3.float()
    energy = feat.abs().mean(dim=1)  # (B, H, W)
    zero = feat.sum() * 0.0

    # Ultralytics RTDETRDetectionModel.loss passes `targets['bboxes']` & `targets['gt_groups']`.
    gt_bboxes = batch.get("bboxes", None)
    if gt_bboxes is None:
        gt_bboxes = batch.get("gt_bboxes", None)
    gt_groups = batch.get("gt_groups", None)
    if gt_bboxes is None:
        return zero
    if gt_groups is None:
        batch_idx = batch.get("batch_idx", None)
        if batch_idx is None:
            return zero
        gt_groups = [int((batch_idx == i).sum().item()) for i in range(b)]

    losses = []
    offset = 0
    for bi in range(b):
        n_gt = int(gt_groups[bi])
        if n_gt <= 0:
            continue
        boxes = gt_bboxes[offset : offset + n_gt]
        offset += n_gt

        fg_mask = torch.zeros((h, w), dtype=torch.bool, device=feat.device)
        for bx in boxes:
            cx, cy, bw, bh = float(bx[0]), float(bx[1]), float(bx[2]), float(bx[3])
            x1 = max(0, min(w - 1, int((cx - 0.5 * bw) * w)))
            x2 = max(x1 + 1, min(w, int((cx + 0.5 * bw) * w) + 1))
            y1 = max(0, min(h - 1, int((cy - 0.5 * bh) * h)))
            y2 = max(y1 + 1, min(h, int((cy + 0.5 * bh) * h) + 1))
            fg_mask[y1:y2, x1:x2] = True

        bg_mask = ~fg_mask
        if not fg_mask.any() or not bg_mask.any():
            continue

        f_i = feat[bi].permute(1, 2, 0)  # (H, W, C)
        e_i = energy[bi]

        fg_feats = f_i[fg_mask]
        rt = e_i[fg_mask].mean()
        zt = F.normalize(fg_feats.mean(dim=0, keepdim=True), dim=-1)  # (1, C)

        bg_energies = e_i[bg_mask]
        k = min(int(topk), int(bg_energies.numel()))
        hard_vals, hard_idx = torch.topk(bg_energies, k=k, largest=True)
        rb_hard = hard_vals.mean()
        bg_feats = F.normalize(f_i[bg_mask][hard_idx], dim=-1)  # (K, C)

        norm_scale = (rt.detach() + rb_hard.detach()).clamp_min(1e-4)
        l_rank = F.relu(margin - (rt - rb_hard) / norm_scale)
        cos_sim = (bg_feats * zt).sum(dim=-1)
        l_sep = F.relu(cos_sim - cos_tau).mean()
        losses.append(l_rank + l_sep)

    if not losses:
        return zero
    return torch.stack(losses).mean().to(feat_p3.dtype)


def patch_backbone_fgbg_aux_loss(
    enable: bool, weight: float = 0.10, margin: float = 0.50, cos_tau: float = 0.15, topk: int = 64
) -> str:
    """Enable or restore train-only Backbone P3 hard-background separation auxiliary loss."""
    global _ORIG_RTDETR_LOSS_FORWARD, _AUX_LOSS_PATCHED, _LAST_AUX_P3
    from ultralytics.models.utils.loss import RTDETRDetectionLoss

    if _ORIG_RTDETR_LOSS_FORWARD is None:
        _ORIG_RTDETR_LOSS_FORWARD = RTDETRDetectionLoss.forward

    _AUX_LOSS_CFG.update(weight=float(weight), margin=float(margin), cos_tau=float(cos_tau), topk=int(topk))
    _LAST_AUX_P3 = None

    if not enable:
        RTDETRDetectionLoss.forward = _ORIG_RTDETR_LOSS_FORWARD
        _AUX_LOSS_PATCHED = False
        return "AuxFGBG=OFF"

    def _wrapped_forward(self, preds, batch, dn_bboxes=None, dn_scores=None, dn_meta=None):
        global _LAST_AUX_P3
        total_loss = _ORIG_RTDETR_LOSS_FORWARD(self, preds, batch, dn_bboxes=dn_bboxes, dn_scores=dn_scores, dn_meta=dn_meta)
        p3 = _LAST_AUX_P3
        _LAST_AUX_P3 = None
        if p3 is not None and p3.requires_grad:
            aux = compute_fgbg_hard_sep_loss(
                p3,
                batch,
                margin=_AUX_LOSS_CFG["margin"],
                cos_tau=_AUX_LOSS_CFG["cos_tau"],
                topk=_AUX_LOSS_CFG["topk"],
            )
            total_loss["loss_class"] = total_loss["loss_class"] + _AUX_LOSS_CFG["weight"] * aux
        return total_loss

    RTDETRDetectionLoss.forward = _wrapped_forward
    _AUX_LOSS_PATCHED = True
    return f"AuxFGBG=ON(w={weight}, m={margin}, tau={cos_tau}, k={topk})"
