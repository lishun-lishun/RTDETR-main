# -*- coding: utf-8 -*-
"""NeckN: Cross-Scale Semantic Difference Gating & Pre-Decoder Soft SNR Calibration (`SNRCalibCCFM`)."""

from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import ConvBNAct, _fuse_conv_bn_to_conv

__all__ = ["CrossDiffStarGate", "PreDecoderSNRCalibrator"]


class CrossDiffStarGate(nn.Module):
    """
    Zero-initialized residual high-frequency semantic gate receiving `[X_low, Y_high_up]`:
      diff = X_low - Bilinear(AvgPool2x2(X_low))
      out  = X_low + gamma * (DiffProj(diff) * Sigmoid(SemGate(Y_high_up)))
    """

    def __init__(self, c_list: List[int], c_out: int = 256):
        super().__init__()
        assert len(c_list) == 2
        self.c_out = int(c_out)
        self.diff_proj = ConvBNAct(c_list[0], self.c_out, k=1, act=False)
        self.sem_gate = ConvBNAct(c_list[1], self.c_out, k=1, act=False)
        self.gamma = nn.Parameter(torch.zeros(1, self.c_out, 1, 1))
        self.fused = False

    def switch_to_deploy(self):
        if getattr(self, "fused", False):
            return self
        with torch.no_grad():
            if hasattr(self.diff_proj, "bn") and isinstance(self.diff_proj.bn, nn.BatchNorm2d):
                self.diff_proj.conv = _fuse_conv_bn_to_conv(
                    self.diff_proj.conv, self.diff_proj.bn, extra_scale=self.gamma
                )
                delattr(self.diff_proj, "bn")
                self.diff_proj.fused = True
            else:
                self.diff_proj.conv.weight.mul_(self.gamma.reshape(-1, 1, 1, 1))
                if self.diff_proj.conv.bias is not None:
                    self.diff_proj.conv.bias.mul_(self.gamma.reshape(-1))
            if hasattr(self, "gamma"):
                delattr(self, "gamma")
        self.sem_gate.switch_to_deploy()
        for p in self.parameters():
            p.requires_grad_(False)
        self.fused = True
        return self

    def forward(self, inputs: List[torch.Tensor]) -> torch.Tensor:
        x_low, y_up = inputs[0], inputs[1]
        low_lp = F.interpolate(
            F.avg_pool2d(x_low, kernel_size=2, stride=2), size=x_low.shape[-2:], mode="bilinear", align_corners=False
        )
        diff = x_low - low_lp
        gate = torch.sigmoid(self.sem_gate(y_up))
        res = self.diff_proj(diff) * gate
        if getattr(self, "fused", False):
            return x_low + res
        return x_low + self.gamma * res


class PreDecoderSNRCalibrator(nn.Module):
    """
    Scale-invariant Pre-Decoder Soft SNR Energy Calibrator countering `LayerNorm` amplitude
    inflation on blank sky tokens while preserving exact identity initialization (`fg_scale=0, bg_scale=0`).
    Computes statistics strictly outside AMP FP16 using peak-normalized RMS ratios (overflow-proof).
    """

    def __init__(self, c1: int, c2: int = 256, init_tau: float = 0.85, init_temp: float = 4.0):
        super().__init__()
        if int(c1) != int(c2):
            raise ValueError(f"PreDecoderSNRCalibrator expects c1 == c2, got {c1} vs {c2}")
        self.c = int(c2)
        self.tau = nn.Parameter(torch.tensor(float(init_tau), dtype=torch.float32))
        self.temp = nn.Parameter(torch.tensor(float(init_temp), dtype=torch.float32))
        self.fg_scale = nn.Parameter(torch.zeros(1, self.c, 1, 1))
        self.bg_scale = nn.Parameter(torch.zeros(1, 1, 1, 1))
        self.bg_proto = nn.Parameter(torch.empty(1, self.c, 1, 1))
        nn.init.normal_(self.bg_proto, mean=0.0, std=0.02)
        self.fused = False

    def switch_to_deploy(self):
        self.fused = True
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        calc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        dev_type = x.device.type if x.device.type in ("cuda", "cpu") else "cuda"
        with torch.amp.autocast(dev_type, enabled=False):
            xf = x.to(calc_dtype)
            peak = xf.detach().abs().amax(dim=(1, 2, 3), keepdim=True).clamp(min=1e-6)
            xn = xf / peak
            rms = torch.sqrt((xn * xn).mean(dim=1, keepdim=True) + 1e-8)
            mean_rms = rms.mean(dim=(2, 3), keepdim=True).clamp(min=1e-6)
            snr = (rms / mean_rms).clamp(0.0, 10.0)

            temp = self.temp.to(calc_dtype).clamp(0.5, 20.0)
            tau = self.tau.to(calc_dtype)
            fg_prob = torch.sigmoid(temp * (snr - tau))

            fg_s = torch.tanh(self.fg_scale.to(calc_dtype))
            bg_s = torch.tanh(self.bg_scale.to(calc_dtype))
            proto = self.bg_proto.to(calc_dtype)
            out = xf * (1.0 + fg_s * fg_prob) + bg_s * (1.0 - fg_prob) * proto
            if x.dtype == torch.float16:
                out = out.clamp(-65000.0, 65000.0)
        return out.to(x.dtype)
