# -*- coding: utf-8 -*-
"""NeckG: Cross-Scale Orthogonal Subspace Innovation Pyramid (COSI-Neck)."""

from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import ConvBNAct

__all__ = ["OrthogonalSubspaceFusion"]


class OrthogonalSubspaceFusion(nn.Module):
    """
    Exact group-wise Gram-Schmidt orthogonal decomposition between [X_anchor, X_src]:
      alpha  = <X_a, X_s> / (||X_a||^2 + eps)
      P_par  = tanh(alpha) * X_a              (bounded shared consensus)
      R_orth = X_s - alpha * X_a              (strictly orthogonal innovation: <R_orth, X_a> == 0)
      Y      = X_a + omega_par * P_par + Psi_innov(R_orth)
    """

    def __init__(self, c_list: List[int], c_out: int = 128, groups: int = 8, upsample_src: bool = True):
        super().__init__()
        assert len(c_list) == 2
        self.c_out = int(c_out)
        self.groups = int(groups)
        assert self.c_out % self.groups == 0
        self.c_g = self.c_out // self.groups
        self.upsample_src = bool(upsample_src)

        self.proj_a = ConvBNAct(c_list[0], self.c_out, k=1, act=False) if c_list[0] != self.c_out else nn.Identity()
        self.proj_s = ConvBNAct(c_list[1], self.c_out, k=1, act=False)
        self.omega_par = nn.Parameter(torch.full((1, self.c_out, 1, 1), 0.2))
        self.psi_innov = ConvBNAct(self.c_out, self.c_out, k=1, g=2, act=True)
        self.fused = False

    def switch_to_deploy(self):
        if getattr(self, "fused", False):
            return self
        if hasattr(self.proj_a, "switch_to_deploy"):
            self.proj_a.switch_to_deploy()
        self.proj_s.switch_to_deploy()
        self.psi_innov.switch_to_deploy()
        for p in self.parameters():
            p.requires_grad_(False)
        self.fused = True
        return self

    def forward(self, inputs: List[torch.Tensor]) -> torch.Tensor:
        xa_raw, xs_raw = inputs[0], inputs[1]
        xa = self.proj_a(xa_raw)
        xs = self.proj_s(xs_raw)
        if self.upsample_src and xs.shape[-2:] != xa.shape[-2:]:
            xs = F.interpolate(xs, size=xa.shape[-2:], mode="bilinear", align_corners=False)

        b, c, h, w = xa.shape
        calc_dtype = torch.float64 if xa.dtype == torch.float64 else torch.float32
        dev_type = xa.device.type if xa.device.type in ("cuda", "cpu") else "cuda"
        with torch.amp.autocast(dev_type, enabled=False):
            xa_f = xa.to(calc_dtype).view(b, self.groups, self.c_g, h, w)
            xs_f = xs.to(calc_dtype).view(b, self.groups, self.c_g, h, w)
            dot = (xa_f * xs_f).sum(dim=2, keepdim=True)
            norm_sq = (xa_f * xa_f).sum(dim=2, keepdim=True) + 1e-4
            alpha = dot / norm_sq
            p_par = (torch.tanh(alpha) * xa_f).reshape(b, c, h, w)
            r_orth = (xs_f - alpha * xa_f).reshape(b, c, h, w)
            if xa.dtype == torch.float16:
                p_par = p_par.clamp(-65000.0, 65000.0)
                r_orth = r_orth.clamp(-65000.0, 65000.0)
            p_par = p_par.to(xa.dtype)
            r_orth = r_orth.to(xa.dtype)

        return xa + self.omega_par.to(xa.dtype) * p_par + self.psi_innov(r_orth)
