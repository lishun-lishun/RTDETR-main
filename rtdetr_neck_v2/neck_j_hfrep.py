# -*- coding: utf-8 -*-
"""NeckJ: Hardware-First Zero-Concat Scale-Absorbed Reparameterized Neck (HF-RepNeck)."""

from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import ConvBNAct, _fuse_conv_bn_tensors, _fuse_conv_bn_to_conv

__all__ = ["PartialSingleHeadAIFI", "AbsorbedScaleAdd", "RepAsymPlainStage"]


class PartialSingleHeadAIFI(nn.Module):
    """
    50% spatial bypass + 50% Single-Head Flash SDPA with non-persistent buffer pos embedding
    and lightweight Conv1x1 FFN.
    """

    def __init__(self, c1: int = 128, attn_ratio: float = 0.5, cm: int = 256):
        super().__init__()
        self.c1 = int(c1)
        self.c_att = int(round(self.c1 * attn_ratio))
        self.c_att -= self.c_att % 4
        self.c_id = self.c1 - self.c_att
        self.qkv = nn.Conv2d(self.c_att, 3 * self.c_att, kernel_size=1, bias=True)
        self.attn_proj = ConvBNAct(self.c_att, self.c_att, k=1, act=False)
        self.merge = ConvBNAct(self.c1, self.c1, k=1, act=False)
        self.ffn1 = ConvBNAct(self.c1, cm, k=1, act=True)
        self.ffn2 = ConvBNAct(cm, self.c1, k=1, act=False)
        self.register_buffer("_pos_buf", torch.empty(0), persistent=False)
        self._cached_hw: Tuple[int, int] = (-1, -1)
        self.fused = False

    def _get_pos(self, w: int, h: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if (
            self._pos_buf.numel() == 0
            or self._cached_hw != (w, h)
            or self._pos_buf.device != device
            or self._pos_buf.dtype != dtype
        ):
            gw = torch.arange(w, device=device, dtype=torch.float32)
            gh = torch.arange(h, device=device, dtype=torch.float32)
            gw, gh = torch.meshgrid(gw, gh, indexing="ij")
            pd = self.c_att // 4
            omega = 1.0 / (10000.0 ** (torch.arange(pd, device=device, dtype=torch.float32) / pd))
            ow = gw.flatten()[..., None] @ omega[None]
            oh = gh.flatten()[..., None] @ omega[None]
            pos = (
                torch.cat([torch.sin(ow), torch.cos(ow), torch.sin(oh), torch.cos(oh)], dim=1)
                .transpose(0, 1)
                .view(1, self.c_att, h, w)
                .to(dtype=dtype)
            )
            self._pos_buf = pos
            self._cached_hw = (w, h)
        return self._pos_buf

    def switch_to_deploy(self):
        if getattr(self, "fused", False):
            return self
        self._pos_buf = torch.empty(0, device=self._pos_buf.device, dtype=self._pos_buf.dtype)
        self._cached_hw = (-1, -1)
        self.attn_proj.switch_to_deploy()
        self.merge.switch_to_deploy()
        self.ffn1.switch_to_deploy()
        self.ffn2.switch_to_deploy()
        for p in self.parameters():
            p.requires_grad_(False)
        self.fused = True
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        x_a, x_id = torch.split(x, [self.c_att, self.c_id], dim=1)
        pos = self._get_pos(w, h, x.device, x.dtype)
        qkv = self.qkv(x_a)
        q, k, v = torch.split(qkv, [self.c_att, self.c_att, self.c_att], dim=1)
        pos_q = F.conv2d(pos, self.qkv.weight[: self.c_att], None)
        pos_k = F.conv2d(pos, self.qkv.weight[self.c_att : 2 * self.c_att], None)
        q = (q + pos_q).flatten(2).transpose(1, 2).unsqueeze(1)
        k = (k + pos_k).flatten(2).transpose(1, 2).unsqueeze(1)
        v = v.flatten(2).transpose(1, 2).unsqueeze(1)
        y_a = F.scaled_dot_product_attention(q, k, v).squeeze(1).transpose(1, 2).reshape(b, self.c_att, h, w)
        y_a = self.attn_proj(y_a)
        h_feat = x + self.merge(torch.cat([y_a, x_id], dim=1))
        return h_feat + self.ffn2(self.ffn1(h_feat))


class AbsorbedScaleAdd(nn.Module):
    """
    Zero-Concat Scale-Absorbed Fusion:
      Train : gamma_a * ConvBN_a(X_a) + Upsample_nearest(gamma_b * ConvBN_b(X_b))
      Deploy: gamma_a, gamma_b & BN absorbed losslessly into Conv1x1_a and Conv1x1_b.
    """

    def __init__(self, c_list: List[int], c_out: int = 128, upsample_b: bool = True):
        super().__init__()
        assert len(c_list) == 2
        self.upsample_b = bool(upsample_b)
        self.conv_a = nn.Conv2d(c_list[0], c_out, 1, bias=False)
        self.bn_a = nn.BatchNorm2d(c_out)
        self.conv_b = nn.Conv2d(c_list[1], c_out, 1, bias=False)
        self.bn_b = nn.BatchNorm2d(c_out)
        self.gamma_a = nn.Parameter(torch.full((1, c_out, 1, 1), 0.5))
        self.gamma_b = nn.Parameter(torch.full((1, c_out, 1, 1), 0.5))
        self.act = nn.SiLU(inplace=False)
        self.fused = False

    def switch_to_deploy(self):
        if getattr(self, "fused", False):
            return self
        with torch.no_grad():
            if hasattr(self, "bn_a"):
                self.conv_a = _fuse_conv_bn_to_conv(self.conv_a, self.bn_a, extra_scale=self.gamma_a)
                delattr(self, "bn_a")
            if hasattr(self, "bn_b"):
                self.conv_b = _fuse_conv_bn_to_conv(self.conv_b, self.bn_b, extra_scale=self.gamma_b)
                delattr(self, "bn_b")
            for attr in ("gamma_a", "gamma_b"):
                if hasattr(self, attr):
                    delattr(self, attr)
        for p in self.parameters():
            p.requires_grad_(False)
        self.fused = True
        return self

    def forward(self, inputs: List[torch.Tensor]) -> torch.Tensor:
        xa, xb = inputs[0], inputs[1]
        if getattr(self, "fused", False):
            ya = self.conv_a(xa)
            yb = self.conv_b(xb)
        else:
            ya = self.gamma_a * self.bn_a(self.conv_a(xa))
            yb = self.gamma_b * self.bn_b(self.conv_b(xb))
        if self.upsample_b and yb.shape[-2:] != ya.shape[-2:]:
            yb = F.interpolate(yb, size=ya.shape[-2:], mode="nearest")
        return self.act(ya + yb)


class RepAsymPlainStage(nn.Module):
    """
    5-branch Asymmetric Structural Reparameterization:
      Train : Conv3x3 + Conv1x3 + Conv3x1 + Conv1x1 + Identity_BN -> SiLU (grouped)
      Deploy: Single nn.Conv2d(c, c, 3, 1, 1, groups=g, bias=True) -> SiLU.
    """

    def __init__(self, c1: int, c2: int, groups: int = 1):
        super().__init__()
        assert c1 == c2
        self.c = int(c1)
        g = int(groups)
        self.groups = g if (self.c % g == 0) else 1
        self.conv3x3 = nn.Conv2d(self.c, self.c, 3, 1, 1, groups=self.groups, bias=False)
        self.bn3x3 = nn.BatchNorm2d(self.c)
        self.conv1x3 = nn.Conv2d(self.c, self.c, (1, 3), 1, (0, 1), groups=self.groups, bias=False)
        self.bn1x3 = nn.BatchNorm2d(self.c)
        self.conv3x1 = nn.Conv2d(self.c, self.c, (3, 1), 1, (1, 0), groups=self.groups, bias=False)
        self.bn3x1 = nn.BatchNorm2d(self.c)
        self.conv1x1 = nn.Conv2d(self.c, self.c, 1, 1, 0, groups=self.groups, bias=False)
        self.bn1x1 = nn.BatchNorm2d(self.c)
        self.bn_id = nn.BatchNorm2d(self.c)
        self.act = nn.SiLU(inplace=False)
        self.fused = False

    def switch_to_deploy(self):
        if getattr(self, "fused", False):
            return self
        with torch.no_grad():
            k33, b33 = _fuse_conv_bn_tensors(self.conv3x3, self.bn3x3)
            k13, b13 = _fuse_conv_bn_tensors(self.conv1x3, self.bn1x3)
            k31, b31 = _fuse_conv_bn_tensors(self.conv3x1, self.bn3x1)
            k11, b11 = _fuse_conv_bn_tensors(self.conv1x1, self.bn1x1)

            c_in_g = self.c // self.groups
            kid = torch.zeros_like(k33)
            for i in range(self.c):
                kid[i, i % c_in_g, 1, 1] = 1.0
            std_id = torch.sqrt(self.bn_id.running_var + self.bn_id.eps)
            t_id = (self.bn_id.weight / std_id).reshape(-1, 1, 1, 1)
            b_id = self.bn_id.bias - self.bn_id.running_mean * self.bn_id.weight / std_id

            k_eq = (
                k33
                + F.pad(k13, [0, 0, 1, 1])
                + F.pad(k31, [1, 1, 0, 0])
                + F.pad(k11, [1, 1, 1, 1])
                + kid * t_id
            )
            b_eq = b33 + b13 + b31 + b11 + b_id

            fused = nn.Conv2d(self.c, self.c, 3, 1, 1, groups=self.groups, bias=True).to(
                device=k_eq.device, dtype=k_eq.dtype
            )
            fused.weight.copy_(k_eq)
            fused.bias.copy_(b_eq)
            self.conv3x3 = fused.requires_grad_(False)
            for attr in ("bn3x3", "conv1x3", "bn1x3", "conv3x1", "bn3x1", "conv1x1", "bn1x1", "bn_id"):
                if hasattr(self, attr):
                    delattr(self, attr)
        for p in self.parameters():
            p.requires_grad_(False)
        self.fused = True
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if getattr(self, "fused", False):
            return self.act(self.conv3x3(x))
        return self.act(
            self.bn3x3(self.conv3x3(x))
            + self.bn1x3(self.conv1x3(x))
            + self.bn3x1(self.conv3x1(x))
            + self.bn1x1(self.conv1x1(x))
            + self.bn_id(x)
        )
