# -*- coding: utf-8 -*-
"""Shared deploy-fusable building blocks for UAV_10Backbones_Suite.

Every reparameterized / wavelet-folded block implements `switch_to_deploy()` and `fuse()`,
guaranteeing clean BN elimination and dense Tensor-Core-friendly convolutions at inference.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from ultralytics.nn.modules.hrnet_lite_suite import (
        _Bottleneck,
        _extract_state_dict,
        _locate_or_download_hrnet_w18,
    )
except Exception:
    _Bottleneck = None
    _extract_state_dict = None
    _locate_or_download_hrnet_w18 = None


# ---------------------------------------------------------------------------
# Exact Conv + BN Fusion Helpers
# ---------------------------------------------------------------------------
def fuse_conv_bn_tensors(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> Tuple[torch.Tensor, torch.Tensor]:
    w = conv.weight
    b = conv.bias if conv.bias is not None else torch.zeros(w.shape[0], device=w.device, dtype=w.dtype)
    std = torch.sqrt(bn.running_var + bn.eps)
    scale = (bn.weight / std).reshape(-1, 1, 1, 1)
    w_fused = w * scale
    b_fused = (b - bn.running_mean) * (bn.weight / std) + bn.bias
    return w_fused, b_fused


def fuse_conv_bn_pair(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
    w_f, b_f = fuse_conv_bn_tensors(conv, bn)
    out = nn.Conv2d(
        conv.in_channels,
        conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=True,
    ).to(device=w_f.device, dtype=w_f.dtype)
    out.weight.copy_(w_f)
    out.bias.copy_(b_f)
    return out.requires_grad_(False)


def _make_act(act: Optional[str]) -> nn.Module:
    if act is None or act == "none":
        return nn.Identity()
    if act == "relu":
        return nn.ReLU(inplace=True)
    if act == "silu":
        return nn.SiLU(inplace=True)
    if act == "relu6":
        return nn.ReLU6(inplace=True)
    raise ValueError(f"Unsupported activation: {act}")


class FusableConvBNAct(nn.Module):
    """Standard Conv+BN+Act that folds cleanly into Conv(bias=True)+Act on `fuse()`."""

    def __init__(
        self,
        c_in: int,
        c_out: int,
        k: int = 3,
        s: int = 1,
        p: Optional[int] = None,
        groups: int = 1,
        act: Optional[str] = "relu",
    ) -> None:
        super().__init__()
        if p is None:
            p = k // 2
        self.conv = nn.Conv2d(c_in, c_out, k, s, p, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(c_out)
        self.act = _make_act(act)
        self.fused = False

    def switch_to_deploy(self) -> None:
        if self.fused:
            return
        with torch.no_grad():
            self.conv = fuse_conv_bn_pair(self.conv, self.bn)
            delattr(self, "bn")
        self.fused = True

    def fuse(self) -> "FusableConvBNAct":
        self.switch_to_deploy()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fused:
            return self.act(self.conv(x))
        return self.act(self.bn(self.conv(x)))


# ---------------------------------------------------------------------------
# 1. RepHFDenseBlock: Dense 3x3 + 1x1 + Identity + Central-Difference (CDC)
#    Folds losslessly into ONE dense 3x3 conv + ONE fused 3x3 conv at deploy!
# ---------------------------------------------------------------------------
class RepDenseConv3x3(nn.Module):
    """4-branch training block (`3x3 + 1x1 + Identity BN + CDC 3x3`) -> 1 dense 3x3 Conv at deploy."""

    def __init__(self, channels: int, use_cdc: bool = True, use_hv: bool = False) -> None:
        super().__init__()
        self.channels = int(channels)
        self.use_cdc = bool(use_cdc)
        self.use_hv = bool(use_hv)
        self.fused = False

        self.conv3 = nn.Conv2d(channels, channels, 3, 1, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(channels)
        self.conv1 = nn.Conv2d(channels, channels, 1, 1, 0, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.bn_id = nn.BatchNorm2d(channels)

        if self.use_cdc:
            self.conv_cdc = nn.Conv2d(channels, channels, 3, 1, 1, bias=False)
            self.bn_cdc = nn.BatchNorm2d(channels)
            nn.init.normal_(self.conv_cdc.weight, std=0.01)

        if self.use_hv:
            self.conv_h = nn.Conv2d(channels, channels, (1, 3), 1, (0, 1), bias=False)
            self.bn_h = nn.BatchNorm2d(channels)
            self.conv_v = nn.Conv2d(channels, channels, (3, 1), 1, (1, 0), bias=False)
            self.bn_v = nn.BatchNorm2d(channels)

    @staticmethod
    def _cdc_kernel(w: torch.Tensor) -> torch.Tensor:
        # Central Difference kernel: w_cdc = w - sum(w, dim=(2,3)) at center (1,1)
        w_sum = w.sum(dim=(2, 3), keepdim=True)
        center = torch.zeros_like(w)
        center[:, :, 1:2, 1:2] = w_sum
        return w - center

    def switch_to_deploy(self) -> None:
        if self.fused:
            return
        with torch.no_grad():
            k_eq, b_eq = fuse_conv_bn_tensors(self.conv3, self.bn3)
            k1, b1 = fuse_conv_bn_tensors(self.conv1, self.bn1)
            k_eq = k_eq + F.pad(k1, [1, 1, 1, 1])
            b_eq = b_eq + b1

            # Identity BN branch
            kid = torch.zeros_like(k_eq)
            idx = torch.arange(self.channels, device=k_eq.device)
            kid[idx, idx, 1, 1] = 1.0
            std_id = torch.sqrt(self.bn_id.running_var + self.bn_id.eps)
            scale_id = (self.bn_id.weight / std_id).reshape(-1, 1, 1, 1)
            k_eq = k_eq + kid * scale_id
            b_eq = b_eq + (self.bn_id.bias - self.bn_id.running_mean * self.bn_id.weight / std_id)

            if self.use_cdc:
                w_cdc = self._cdc_kernel(self.conv_cdc.weight)
                std_c = torch.sqrt(self.bn_cdc.running_var + self.bn_cdc.eps)
                scale_c = (self.bn_cdc.weight / std_c).reshape(-1, 1, 1, 1)
                k_eq = k_eq + w_cdc * scale_c
                b_eq = b_eq + (self.bn_cdc.bias - self.bn_cdc.running_mean * self.bn_cdc.weight / std_c)

            if self.use_hv:
                kh, bh = fuse_conv_bn_tensors(self.conv_h, self.bn_h)
                kv, bv = fuse_conv_bn_tensors(self.conv_v, self.bn_v)
                k_eq = k_eq + F.pad(kh, [0, 0, 1, 1]) + F.pad(kv, [1, 1, 0, 0])
                b_eq = b_eq + bh + bv

            fused = nn.Conv2d(self.channels, self.channels, 3, 1, 1, bias=True).to(
                device=k_eq.device, dtype=k_eq.dtype
            )
            fused.weight.copy_(k_eq)
            fused.bias.copy_(b_eq)
            self.conv3 = fused.requires_grad_(False)

            for attr in ("bn3", "conv1", "bn1", "bn_id", "conv_cdc", "bn_cdc", "conv_h", "bn_h", "conv_v", "bn_v"):
                if hasattr(self, attr):
                    delattr(self, attr)
        self.fused = True

    def fuse(self) -> "RepDenseConv3x3":
        self.switch_to_deploy()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fused:
            return self.conv3(x)
        out = self.bn3(self.conv3(x)) + self.bn1(self.conv1(x)) + self.bn_id(x)
        if self.use_cdc:
            w_cdc = self._cdc_kernel(self.conv_cdc.weight)
            out = out + self.bn_cdc(F.conv2d(x, w_cdc, bias=None, stride=1, padding=1))
        if self.use_hv:
            out = out + self.bn_h(self.conv_h(x)) + self.bn_v(self.conv_v(x))
        return out


class RepHFDenseBlock(nn.Module):
    """Tensor-Core-friendly residual dense block: RepDenseConv3x3 -> ReLU -> FusableConv3x3 + skip."""

    def __init__(self, channels: int, use_cdc: bool = True, use_hv: bool = False) -> None:
        super().__init__()
        self.conv1 = RepDenseConv3x3(channels, use_cdc=use_cdc, use_hv=use_hv)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = FusableConvBNAct(channels, channels, k=3, s=1, p=1, act=None)

    def switch_to_deploy(self) -> None:
        self.conv1.switch_to_deploy()
        self.conv2.switch_to_deploy()

    def fuse(self) -> "RepHFDenseBlock":
        self.switch_to_deploy()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(x + self.conv2(self.relu(self.conv1(x))))


# ---------------------------------------------------------------------------
# 2. OrthogonalHaarFold: Haar 2x2 Subbands + 1x1 Mix -> Single Conv2x2(s=2)
# ---------------------------------------------------------------------------
class OrthogonalHaarFold(nn.Module):
    """Training: Fixed orthogonal 2x2 Haar DWT (LL, LH, HL, HH) + 1x1 linear mix + BN.
    Deploy (`switch_to_deploy()`): Strictly folds into ONE `Conv2d(c_in, c_out, k=2, s=2, p=0, bias=True)`!
    """

    def __init__(self, c_in: int, c_out: int, act: Optional[str] = "relu") -> None:
        super().__init__()
        self.c_in = int(c_in)
        self.c_out = int(c_out)
        self.fused = False

        # Orthogonal 2x2 Haar basis (4, 1, 2, 2)
        h = torch.tensor(
            [
                [[0.5, 0.5], [0.5, 0.5]],    # LL
                [[0.5, 0.5], [-0.5, -0.5]],  # LH
                [[0.5, -0.5], [0.5, -0.5]],  # HL
                [[0.5, -0.5], [-0.5, 0.5]],  # HH
            ],
            dtype=torch.float32,
        )
        # Repeat per channel: shape [4*c_in, 1, 2, 2] for depthwise grouped conv
        haar_w = h.unsqueeze(0).repeat(self.c_in, 1, 1, 1).reshape(4 * self.c_in, 1, 2, 2)
        self.register_buffer("haar_w", haar_w)
        self.mix = nn.Conv2d(4 * self.c_in, self.c_out, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn = nn.BatchNorm2d(self.c_out)
        self.act = _make_act(act)
        self.fused_conv: Optional[nn.Conv2d] = None

    def switch_to_deploy(self) -> None:
        if self.fused:
            return
        with torch.no_grad():
            w_mix, b_mix = fuse_conv_bn_tensors(self.mix, self.bn)  # [c_out, 4*c_in, 1, 1]
            # Collapse W_mix [c_out, c_in, 4] with Haar basis [c_in, 4, 2, 2] -> [c_out, c_in, 2, 2]
            w_m = w_mix.reshape(self.c_out, self.c_in, 4)
            h_b = self.haar_w.to(dtype=w_m.dtype, device=w_m.device).reshape(self.c_in, 4, 2, 2)
            w_eq = torch.einsum("ocf,cfhw->ochw", w_m, h_b).contiguous()
            conv = nn.Conv2d(self.c_in, self.c_out, kernel_size=2, stride=2, padding=0, bias=True).to(
                device=w_eq.device, dtype=w_eq.dtype
            )
            conv.weight.copy_(w_eq)
            conv.bias.copy_(b_mix)
            self.fused_conv = conv.requires_grad_(False)
            for attr in ("mix", "bn"):
                if hasattr(self, attr):
                    delattr(self, attr)
        self.fused = True

    def fuse(self) -> "OrthogonalHaarFold":
        self.switch_to_deploy()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fused and self.fused_conv is not None:
            return self.act(self.fused_conv(x))
        w = self.haar_w.to(dtype=x.dtype, device=x.device)
        sub = F.conv2d(x, w, bias=None, stride=2, padding=0, groups=self.c_in)
        return self.act(self.bn(self.mix(sub)))


# ---------------------------------------------------------------------------
# 3. SemanticP2Gate: Single Top-Down P3/P4 -> P2 Spatial + Channel Gate
# ---------------------------------------------------------------------------
class SemanticP2Gate(nn.Module):
    """Generates spatial & channel semantic mask from (P3, P4) to suppress P2 background clutter."""

    def __init__(self, c_p3: int, c_p4: int, c_p2: int, mid: int = 32) -> None:
        super().__init__()
        self.p3_proj = FusableConvBNAct(c_p3, mid, k=1, s=1, p=0, act="relu")
        self.p4_proj = FusableConvBNAct(c_p4, mid, k=1, s=1, p=0, act="relu")
        self.spatial_head = nn.Conv2d(mid, 1, kernel_size=3, stride=1, padding=1, bias=True)
        self.channel_head = nn.Conv2d(mid, c_p2, kernel_size=1, stride=1, padding=0, bias=True)
        # Initialize bias positively so at Epoch 0 gate passes ~0.73 of P2 signal cleanly
        nn.init.constant_(self.spatial_head.bias, 1.0)
        nn.init.constant_(self.channel_head.bias, 1.0)

    def switch_to_deploy(self) -> None:
        self.p3_proj.switch_to_deploy()
        self.p4_proj.switch_to_deploy()

    def fuse(self) -> "SemanticP2Gate":
        self.switch_to_deploy()
        return self

    def forward(self, p2: torch.Tensor, p3: torch.Tensor, p4: torch.Tensor) -> torch.Tensor:
        s3 = self.p3_proj(p3)
        s4 = F.interpolate(self.p4_proj(p4), size=p3.shape[-2:], mode="bilinear", align_corners=False)
        sem = s3 + s4
        sp_mask = torch.sigmoid(
            F.interpolate(self.spatial_head(sem), size=p2.shape[-2:], mode="bilinear", align_corners=False)
        )
        ch_mask = torch.sigmoid(self.channel_head(F.adaptive_avg_pool2d(sem, 1)))
        return p2 * sp_mask * ch_mask


# ---------------------------------------------------------------------------
# 4. FoveaSparseRefiner: Bio-Inspired Foveated High-Res Focusing (B6)
# ---------------------------------------------------------------------------
class FoveaSparseRefiner(nn.Module):
    """Predicts sparse foreground saliency at P3/P4, sharpens Top-K regions via temperature softmax-gate,
    focuses P2 refinement onto suspicious tiny-UAV zones, and folds back into P3.
    """

    def __init__(self, c_p2: int, c_p3: int, c_p4: int, mid: int = 32) -> None:
        super().__init__()
        self.p3_sal = FusableConvBNAct(c_p3, mid, k=1, s=1, p=0, act="relu")
        self.p4_sal = FusableConvBNAct(c_p4, mid, k=1, s=1, p=0, act="relu")
        self.sal_logit = nn.Conv2d(mid, 1, kernel_size=3, stride=1, padding=1, bias=True)
        self.log_temp = nn.Parameter(torch.tensor(0.5))
        self.p2_focus = FusableConvBNAct(c_p2, c_p2, k=3, s=1, p=1, act="relu")
        self.fold = OrthogonalHaarFold(c_p2, c_p3, act=None)
        self.gamma = nn.Parameter(torch.zeros(1))

    def switch_to_deploy(self) -> None:
        self.p3_sal.switch_to_deploy()
        self.p4_sal.switch_to_deploy()
        self.p2_focus.switch_to_deploy()
        self.fold.switch_to_deploy()

    def fuse(self) -> "FoveaSparseRefiner":
        self.switch_to_deploy()
        return self

    def forward(self, p2: torch.Tensor, p3: torch.Tensor, p4: torch.Tensor) -> torch.Tensor:
        sal_feat = self.p3_sal(p3) + F.interpolate(
            self.p4_sal(p4), size=p3.shape[-2:], mode="bilinear", align_corners=False
        )
        logits = self.sal_logit(sal_feat)  # [B, 1, 80, 80]
        # Contrast-normalized foveal sharpening: suppress flat sky, amplify sparse peaks
        mean = logits.mean(dim=(2, 3), keepdim=True)
        std = logits.std(dim=(2, 3), keepdim=True).clamp(min=1e-4)
        temp = self.log_temp.exp().clamp(0.5, 4.0)
        fovea_p3 = torch.sigmoid(temp * (logits - mean) / std)
        fovea_p2 = F.interpolate(fovea_p3, size=p2.shape[-2:], mode="bilinear", align_corners=False)
        refined_p2 = p2 + self.p2_focus(p2 * fovea_p2)
        return p3 + self.gamma * self.fold(refined_p2)


# ---------------------------------------------------------------------------
# 5. ISTARPCARefiner: Unrolled Low-Rank Background / Sparse Point-Target (B8)
# ---------------------------------------------------------------------------
class ISTARPCARefiner(nn.Module):
    """2-step unrolled ISTA RPCA decomposition on P2:
       B = LowRankAvgPool(X), R = X - B, S = SoftThreshold(R, tau)
    Explicitly separates smooth sky/cloud background from sparse tiny UAV point anomalies.
    """

    def __init__(self, c_p2: int, c_p3: int, c_p4: int) -> None:
        super().__init__()
        self.step1_conv = FusableConvBNAct(c_p2, c_p2, k=3, s=1, p=1, groups=c_p2, act=None)
        self.step2_conv = FusableConvBNAct(c_p2, c_p2, k=3, s=1, p=1, groups=c_p2, act=None)
        self.log_tau1 = nn.Parameter(torch.full((1, c_p2, 1, 1), -2.5))
        self.log_tau2 = nn.Parameter(torch.full((1, c_p2, 1, 1), -2.5))
        self.sem_gate = SemanticP2Gate(c_p3, c_p4, c_p2, mid=24)
        self.fold = OrthogonalHaarFold(c_p2, c_p3, act=None)
        self.gamma = nn.Parameter(torch.zeros(1))

    @staticmethod
    def _soft_thresh(r: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        return torch.sign(r) * F.relu(r.abs() - tau)

    def switch_to_deploy(self) -> None:
        self.step1_conv.switch_to_deploy()
        self.step2_conv.switch_to_deploy()
        self.sem_gate.switch_to_deploy()
        self.fold.switch_to_deploy()

    def fuse(self) -> "ISTARPCARefiner":
        self.switch_to_deploy()
        return self

    def forward(self, p2: torch.Tensor, p3: torch.Tensor, p4: torch.Tensor) -> torch.Tensor:
        # Step 1: low-rank background subtraction + soft thresholding
        b1 = F.avg_pool2d(p2, kernel_size=5, stride=1, padding=2)
        s1 = self._soft_thresh(self.step1_conv(p2 - b1), self.log_tau1.exp())
        # Step 2: residual refinement of sparse point-target component
        b2 = F.avg_pool2d(p2 - s1, kernel_size=5, stride=1, padding=2)
        s2 = self._soft_thresh(s1 + self.step2_conv(p2 - b2 - s1), self.log_tau2.exp())
        # Semantic modulation suppresses non-UAV sparse edges before folding into P3
        guided = self.sem_gate(s2, p3, p4)
        return p3 + self.gamma * self.fold(guided)


# ---------------------------------------------------------------------------
# 6. DenseStarBlock: Dense Tensor-Core Star Nonlinearity (B10)
# ---------------------------------------------------------------------------
class DenseStarBlock(nn.Module):
    """Dense (non-fragmented) Rep3x3 spatial conv -> dual 1x1 ReLU6(a)*b Star Op -> 1x1 projection."""

    def __init__(self, channels: int, expand: float = 1.5) -> None:
        super().__init__()
        hidden = max(channels, int(round(channels * expand)))
        self.sconv = RepDenseConv3x3(channels, use_cdc=True, use_hv=False)
        self.f12 = FusableConvBNAct(channels, hidden * 2, k=1, s=1, p=0, act=None)
        self.proj = FusableConvBNAct(hidden, channels, k=1, s=1, p=0, act=None)
        self.relu = nn.ReLU(inplace=True)
        # Zero-init residual projection for stable training
        nn.init.constant_(self.proj.bn.weight, 0.0)
        nn.init.constant_(self.proj.bn.bias, 0.0)

    def switch_to_deploy(self) -> None:
        self.sconv.switch_to_deploy()
        self.f12.switch_to_deploy()
        self.proj.switch_to_deploy()

    def fuse(self) -> "DenseStarBlock":
        self.switch_to_deploy()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.f12(self.sconv(x)).chunk(2, dim=1)
        out = self.proj(F.relu6(a, inplace=False) * b)
        return self.relu(x + out)


# ---------------------------------------------------------------------------
# 7. LightHGBlock: HGNetv2-Style Multi-Layer Dense Feature Aggregation (B9)
# ---------------------------------------------------------------------------
class LightHGBlock(nn.Module):
    """Dense multi-layer aggregation block inspired by RT-DETR's HGNetv2, using fusable ConvBNAct."""

    def __init__(self, c_in: int, c_mid: int, c_out: int, n_layers: int = 3, shortcut: bool = True) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [FusableConvBNAct(c_in if i == 0 else c_mid, c_mid, k=3, s=1, p=1, act="relu") for i in range(n_layers)]
        )
        self.squeeze = FusableConvBNAct(c_in + n_layers * c_mid, c_out // 2, k=1, s=1, p=0, act="relu")
        self.excite = FusableConvBNAct(c_out // 2, c_out, k=1, s=1, p=0, act="relu")
        self.add = shortcut and (c_in == c_out)

    def switch_to_deploy(self) -> None:
        for m in self.layers:
            m.switch_to_deploy()
        self.squeeze.switch_to_deploy()
        self.excite.switch_to_deploy()

    def fuse(self) -> "LightHGBlock":
        self.switch_to_deploy()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = [x]
        for layer in self.layers:
            feats.append(layer(feats[-1]))
        out = self.excite(self.squeeze(torch.cat(feats, dim=1)))
        return out + x if self.add else out


# ---------------------------------------------------------------------------
# 8. Shared Pretrained HRNet-W18 Stem (Configurable Stage1 Depth: 1 / 2 / 4)
# ---------------------------------------------------------------------------
class _LocalBottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes: int, planes: int, stride: int = 1, downsample: Optional[nn.Module] = None) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * 4, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * 4)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        return self.relu(out + identity)


class PretrainedHRStem(nn.Module):
    """HRNet-W18 Stem (`conv1, conv2, layer1[0:num_s1_blocks], transition1`) with exact pretrained loading.
    - `num_s1_blocks=1`: Trimmed low-latency stem (~9.2 GFLOPs, used in S1/S2/S3/B6/B8/B9/B10)
    - `num_s1_blocks=2`: Half Stage1 stem (used in B5)
    - `num_s1_blocks=4`: Full HRNet Stage1 stem (+10.7 GFLOPs, isolated ablation in B4)
    """

    def __init__(self, num_s1_blocks: int = 1, emit_p3: bool = True) -> None:
        super().__init__()
        assert 1 <= num_s1_blocks <= 4
        self.num_s1_blocks = int(num_s1_blocks)
        self.emit_p3 = bool(emit_p3)
        self.fused = False

        self.conv1 = nn.Conv2d(3, 64, 3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.conv2 = nn.Conv2d(64, 64, 3, stride=2, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)

        blk_cls = _Bottleneck if _Bottleneck is not None else _LocalBottleneck
        down = nn.Sequential(nn.Conv2d(64, 256, 1, stride=1, bias=False), nn.BatchNorm2d(256))
        layers = [blk_cls(64, 64, stride=1, downsample=down)]
        for _ in range(1, self.num_s1_blocks):
            layers.append(blk_cls(256, 64, stride=1, downsample=None))
        self.layer1 = nn.Sequential(*layers)

        self.trans_p2 = nn.Sequential(nn.Conv2d(256, 18, 3, 1, 1, bias=False), nn.BatchNorm2d(18), nn.ReLU(inplace=True))
        if self.emit_p3:
            self.trans_p3 = nn.Sequential(
                nn.Conv2d(256, 36, 3, 2, 1, bias=False), nn.BatchNorm2d(36), nn.ReLU(inplace=True)
            )
        else:
            self.trans_p3 = None

    def load_from_hrnet_sd(self, sd: Dict[str, torch.Tensor]) -> int:
        own = self.state_dict()
        loaded = 0
        # Direct stem + layer1 keys match HRNet-W18 verbatim
        for k, v in own.items():
            if k in sd and sd[k].shape == v.shape:
                own[k].copy_(sd[k])
                loaded += 1
        # Map transition1.0 -> trans_p2, transition1.1.0 -> trans_p3
        for idx, sub in ((0, "conv"), (1, "bn")):
            for suf in ("weight", "bias", "running_mean", "running_var", "num_batches_tracked"):
                src_p2 = f"transition1.0.{idx}.{suf}"
                dst_p2 = f"trans_p2.{idx}.{suf}"
                if src_p2 in sd and dst_p2 in own and sd[src_p2].shape == own[dst_p2].shape:
                    own[dst_p2].copy_(sd[src_p2])
                    loaded += 1
                if self.emit_p3:
                    src_p3 = f"transition1.1.0.{idx}.{suf}"
                    dst_p3 = f"trans_p3.{idx}.{suf}"
                    if src_p3 in sd and dst_p3 in own and sd[src_p3].shape == own[dst_p3].shape:
                        own[dst_p3].copy_(sd[src_p3])
                        loaded += 1
        return loaded

    def switch_to_deploy(self) -> None:
        if self.fused:
            return
        with torch.no_grad():
            self.conv1 = fuse_conv_bn_pair(self.conv1, self.bn1)
            self.conv2 = fuse_conv_bn_pair(self.conv2, self.bn2)
            delattr(self, "bn1")
            delattr(self, "bn2")
            self.trans_p2 = nn.Sequential(fuse_conv_bn_pair(self.trans_p2[0], self.trans_p2[1]), nn.ReLU(inplace=True))
            if self.trans_p3 is not None:
                self.trans_p3 = nn.Sequential(
                    fuse_conv_bn_pair(self.trans_p3[0], self.trans_p3[1]), nn.ReLU(inplace=True)
                )
        self.fused = True

    def fuse(self) -> "PretrainedHRStem":
        self.switch_to_deploy()
        return self

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self.fused:
            x = self.relu(self.conv1(x))
            x = self.relu(self.conv2(x))
        else:
            x = self.relu(self.bn1(self.conv1(x)))
            x = self.relu(self.bn2(self.conv2(x)))
        x = self.layer1(x)
        p2 = self.trans_p2(x)
        p3 = self.trans_p3(x) if self.trans_p3 is not None else None
        return p2, p3


def load_hrnet_w18_sd(pretrained: bool = True, pretrained_path: Optional[str] = None) -> Optional[Dict[str, torch.Tensor]]:
    if not pretrained and not pretrained_path:
        return None
    if _locate_or_download_hrnet_w18 is not None and _extract_state_dict is not None:
        try:
            ckpt = _locate_or_download_hrnet_w18(pretrained_path)
            return _extract_state_dict(ckpt)
        except Exception as e:
            print(f"[WARN] Could not load HRNet-W18 pretrained weights ({e}); falling back to random init.", flush=True)
            return None
    if pretrained_path and Path(pretrained_path).is_file():
        obj = torch.load(pretrained_path, map_location="cpu")
        return obj.get("state_dict", obj) if isinstance(obj, dict) else None
    return None
