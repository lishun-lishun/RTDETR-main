"""Asymmetric UAV-specific dual-stream R18 backbone for a strict 2x2x2 factorial ablation.

Three independent binary switches, each controlling one orthogonal mechanism:

  P (phase)  : Multi-rate dyadic lattice phase alignment.
               1) Stride-2 shortcuts (P3, P4, P5): AvgPool2d(2,2,0) (centroid at 2i+0.5)
                  -> AvgPool2d(3,2,1, count_include_pad=False) (centroid strictly at 2i).
               2) Cross-scale 2x upsamplings (P4 -> P3 and P3 -> H when D=1): nearest-neighbour
                  block repeat -> exact deterministic dyadic lattice linear interpolation aligned
                  to the 4i / 8p / 16r convolution lattice.
               Adds 0 parameters and 0 GFLOPs.

  D (dual)   : Asymmetric UAV high-low resolution dual-stream backbone with P5 capacity reallocation.
               1) Reallocates P5 second BasicBlock hidden width 512 -> 256 (preserving 512-ch output
                  and exact native Neck input_proj.2 interface).
               2) Maintains a narrow stride-4 stream H (32 ch, 160x160) with two UAVResBlocks and
                  hierarchical P4 -> P3 -> H top-down semantic residual feedback:
                  - UAVContrastMix extracts 4 parallel physical UAV cues on a 5x5 support:
                      (a) 3x3 local core texture,
                      (b) zero-DC point contrast (delta - Avg3x3) for <8 px point UAVs,
                      (c) zero-DC annular local contrast (Avg3x3 - Avg5x5_ring) for 8-20 px UAV bodies
                          against sky/cloud clutter without 3x3 self-cancellation,
                      (d) 1x5 + 5x1 axial strip convolutions for horizontal wingspan / vertical rotor-arm
                          extent estimation;
                    and algebraically folds all 4 branches into ONE 5x5 depthwise Conv2d at deploy!
                  - SubCellPhaseReadout folds 2x2 stride-4 sub-cells (pixel_unshuffle + 1x1 ConvNorm)
                    into P3 (128x80x80), and algebraically collapses into ONE Conv2d(32,128,k=2,s=2)
                    at deploy (zero pixel_unshuffle memory copy at inference).

  A (aux)    : Training-only P2 stride-4 auxiliary supervision head (centre Gaussian heatmap,
               continuous sub-cell centre offset, and scale-weighted GIoU + log-L1 4-edge regression).
               Constructed under fork_rng so enabling A never alters initial weights of any main layer.
               Auxiliary predictions never enter the main inference path; physically deleted at deploy.

When (P, D, A) = (False, False, False) ("V000"), the backbone is bit-for-bit identical in graph,
initial weights, parameter count (19,873,044) and GFLOPs (58.0129G) to native RT-DETR-R18.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from ultralytics.nn.modules.block import BasicBlock, Blocks, ConvNormLayer

VARIANTS = {
    "V000": (False, False, False),
    "VP00": (True, False, False),
    "V0D0": (False, True, False),
    "VPD0": (True, True, False),
    "V00A": (False, False, True),
    "VP0A": (True, False, True),
    "V0DA": (False, True, True),
    "VPDA": (True, True, True),
}

H_CH = 32
C5_INNER = 256


def dyadic_upsample_2x(x: torch.Tensor) -> torch.Tensor:
    """Exact deterministic 2x linear interpolation on the dyadic conv lattice x_fine(2p+d) = p + d/2.

    Uses pure tensor arithmetic when gradients are enabled (100% deterministic CUDA backward) and
    the mathematically identical single-kernel padded align_corners=True bilinear interpolation at inference.
    """
    b, c, h, w = x.shape
    if not torch.is_grad_enabled():
        xp = F.pad(x, (0, 1, 0, 1), mode="replicate")
        return F.interpolate(xp, size=(2 * h + 1, 2 * w + 1), mode="bilinear", align_corners=True)[:, :, :2 * h, :2 * w]
    x_r = torch.cat((x[:, :, :, 1:], x[:, :, :, -1:]), dim=3)
    wx = torch.stack((x, 0.5 * (x + x_r)), dim=4).reshape(b, c, h, 2 * w)
    y_b = torch.cat((wx[:, :, 1:, :], wx[:, :, -1:, :]), dim=2)
    return torch.stack((wx, 0.5 * (wx + y_b)), dim=3).reshape(b, c, 2 * h, 2 * w)


def dyadic_upsample_4x(x: torch.Tensor) -> torch.Tensor:
    """Two cascaded dyadic 2x interpolations (exact 4x dyadic lattice linear interpolation)."""
    return dyadic_upsample_2x(dyadic_upsample_2x(x))


@torch.no_grad()
def _fuse_conv_bn_weights(conv_w: torch.Tensor, conv_b: torch.Tensor | None, bn: nn.BatchNorm2d):
    gamma = bn.weight
    beta = bn.bias
    mean = bn.running_mean
    var_sqrt = torch.sqrt(bn.running_var + bn.eps)
    scale = gamma / var_sqrt
    w = conv_w * scale.reshape(-1, *([1] * (conv_w.ndim - 1)))
    b = beta - mean * scale if conv_b is None else (conv_b - mean) * scale + beta
    return w, b


def _make_fixed_uav_contrast_kernels(ch: int, device=None, dtype=torch.float32):
    """Construct exact 5x5 depthwise kernels for zero-DC point DoG (3x3) and zero-DC annular LCM (3x3 vs 5x5)."""
    # 1) Point DoG 3x3 embedded in 5x5: center = +8/9, 8-neighbours = -1/9, outer 5x5 ring = 0 (sum == 0)
    k_pt = torch.zeros((1, 1, 5, 5), device=device, dtype=dtype)
    k_pt[:, :, 1:4, 1:4] = -1.0 / 9.0
    k_pt[:, :, 2, 2] = 8.0 / 9.0

    # 2) Annular LCM 5x5: inner 3x3 core = +1/9 each (sum=+1), outer 16-cell 5x5 ring = -1/16 each (sum=-1), total sum == 0
    k_ann = torch.full((1, 1, 5, 5), -1.0 / 16.0, device=device, dtype=dtype)
    k_ann[:, :, 1:4, 1:4] = 1.0 / 9.0

    return k_pt.repeat(ch, 1, 1, 1), k_ann.repeat(ch, 1, 1, 1)


class UAVContrastMix(nn.Module):
    """4-branch physical UAV feature extractor on 5x5 support; algebraically folds to 1 DWConv5x5 + 1 PWConv1x1.

    Branches (training):
      1) dw_core : 3x3 depthwise conv + BN (local core appearance)
      2) pt_dog  : fixed zero-DC 3x3 point impulse contrast + BN (<8 px distant point UAVs)
      3) ann_lcm : fixed zero-DC 3x3-vs-5x5 annular contrast + BN (8-20 px UAV bodies vs outer sky ring)
      4) axial   : 1x5 + 5x1 depthwise strip convs + BN (wingspan & rotor-arm horizontal/vertical extent)
    Followed by ReLU and 1x1 pointwise ConvNormLayer(ch -> ch, act='relu').
    """

    def __init__(self, ch: int = H_CH):
        super().__init__()
        self.ch = ch
        self.deploy_dw: nn.Conv2d | None = None

        self.dw_core = nn.Conv2d(ch, ch, 3, 1, 1, groups=ch, bias=False)
        self.bn_core = nn.BatchNorm2d(ch)

        k_pt, k_ann = _make_fixed_uav_contrast_kernels(ch)
        self.register_buffer("k_pt", k_pt)
        self.register_buffer("k_ann", k_ann)
        self.bn_pt = nn.BatchNorm2d(ch)
        self.bn_ann = nn.BatchNorm2d(ch)

        self.dw_1x5 = nn.Conv2d(ch, ch, (1, 5), 1, (0, 2), groups=ch, bias=False)
        self.dw_5x1 = nn.Conv2d(ch, ch, (5, 1), 1, (2, 0), groups=ch, bias=False)
        self.bn_ax = nn.BatchNorm2d(ch)

        self.act = nn.ReLU(inplace=True)
        self.pw = ConvNormLayer(ch, ch, 1, 1, act="relu")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.deploy_dw is not None:
            return self.pw(self.act(self.deploy_dw(x)))
        y_core = self.bn_core(self.dw_core(x))
        y_pt = self.bn_pt(F.conv2d(x, self.k_pt, padding=2, groups=self.ch))
        y_ann = self.bn_ann(F.conv2d(x, self.k_ann, padding=2, groups=self.ch))
        y_ax = self.bn_ax(self.dw_1x5(x) + self.dw_5x1(x))
        return self.pw(self.act(y_core + y_pt + y_ann + y_ax))

    @torch.no_grad()
    def switch_to_deploy(self):
        if self.deploy_dw is not None:
            return
        dev = self.dw_core.weight.device
        dt = self.dw_core.weight.dtype

        # 1) Pad 3x3 core to 5x5
        w_core5 = torch.zeros((self.ch, 1, 5, 5), device=dev, dtype=dt)
        w_core5[:, :, 1:4, 1:4] = self.dw_core.weight
        w1, b1 = _fuse_conv_bn_weights(w_core5, None, self.bn_core)

        # 2) Fixed zero-DC point DoG + BN
        w2, b2 = _fuse_conv_bn_weights(self.k_pt.to(device=dev, dtype=dt), None, self.bn_pt)

        # 3) Fixed zero-DC annular LCM + BN
        w3, b3 = _fuse_conv_bn_weights(self.k_ann.to(device=dev, dtype=dt), None, self.bn_ann)

        # 4) Sum of 1x5 and 5x1 embedded into 5x5 + BN
        w_ax5 = torch.zeros((self.ch, 1, 5, 5), device=dev, dtype=dt)
        w_ax5[:, :, 2:3, :] += self.dw_1x5.weight
        w_ax5[:, :, :, 2:3] += self.dw_5x1.weight
        w4, b4 = _fuse_conv_bn_weights(w_ax5, None, self.bn_ax)

        dw = nn.Conv2d(self.ch, self.ch, 5, 1, 2, groups=self.ch, bias=True).to(device=dev, dtype=dt)
        dw.weight.copy_(w1 + w2 + w3 + w4)
        dw.bias.copy_(b1 + b2 + b3 + b4)
        self.deploy_dw = dw

        del self.dw_core, self.bn_core, self.bn_pt, self.bn_ann, self.dw_1x5, self.dw_5x1, self.bn_ax
        del self.k_pt, self.k_ann


class UAVResBlock(nn.Module):
    """Residual stride-4 block pairing UAVContrastMix (clutter/span cue extraction) with 3x3 spatial mixing."""

    def __init__(self, ch: int = H_CH):
        super().__init__()
        self.csmix = UAVContrastMix(ch)
        self.conv = ConvNormLayer(ch, ch, 3, 1, act=None)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv(self.csmix(x)) + x)


class SubCellPhaseReadout(nn.Module):
    """Space-to-Depth (pixel_unshuffle, r=2) + 1x1 ConvNorm; algebraically folds to Conv2d(ch, c_out, k=2, s=2)."""

    def __init__(self, cin: int = H_CH, cout: int = 128):
        super().__init__()
        self.cin = cin
        self.cout = cout
        self.fold = ConvNormLayer(4 * cin, cout, 1, 1, act=None)
        self.deploy_conv: nn.Conv2d | None = None

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        if self.deploy_conv is not None:
            return self.deploy_conv(h)
        return self.fold(F.pixel_unshuffle(h, 2))

    @torch.no_grad()
    def switch_to_deploy(self):
        if self.deploy_conv is not None:
            return
        if hasattr(self.fold, "norm"):
            w, b = _fuse_conv_bn_weights(self.fold.conv.weight, self.fold.conv.bias, self.fold.norm)
        else:
            w, b = self.fold.conv.weight, self.fold.conv.bias
        # pixel_unshuffle(h, 2) maps channel c and sub-offset (dy, dx) in {0,1}x{0,1} to channel 4*c + 2*dy + dx
        conv = nn.Conv2d(self.cin, self.cout, kernel_size=2, stride=2, padding=0, bias=True).to(
            device=w.device, dtype=w.dtype
        )
        conv.weight.copy_(w.reshape(self.cout, self.cin, 2, 2))
        if b is not None:
            conv.bias.copy_(b)
        else:
            conv.bias.zero_()
        self.deploy_conv = conv
        del self.fold


class P5ReallocBlock(nn.Module):
    """P5 second BasicBlock with internal width C5_INNER=256, preserving 512-ch output and identity skip."""

    def __init__(self, c: int = 512, hidden: int = C5_INNER):
        super().__init__()
        self.branch2a = ConvNormLayer(c, hidden, 3, 1, act="relu")
        self.branch2b = ConvNormLayer(hidden, c, 3, 1, act=None)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.branch2b(self.branch2a(x)) + x)


class HighResStream(nn.Module):
    """Asymmetric narrow stride-4 UAV stream (32 ch @ 160x160) with P4->P3->H semantic cascade & S2D readout."""

    def __init__(self, c2: int = 64, c3: int = 128, c4: int = 256, ch: int = H_CH, phase_align: bool = False):
        super().__init__()
        self.phase_align = phase_align
        self.entry = ConvNormLayer(c2, ch, 1, 1, act="relu")
        self.block1 = UAVResBlock(ch)
        self.sem_4to3 = ConvNormLayer(c4, c3, 1, 1, act=None)
        self.sem_3toh = ConvNormLayer(c3, ch, 1, 1, act=None)
        self.block2 = UAVResBlock(ch)
        self.readout = SubCellPhaseReadout(ch, c3)

    def _up2x(self, x: torch.Tensor, target_hw: tuple[int, int]) -> torch.Tensor:
        if self.phase_align:
            return dyadic_upsample_2x(x)
        return F.interpolate(x, size=target_hw, mode="nearest")

    def forward(self, p2: torch.Tensor, p3: torch.Tensor, p4: torch.Tensor):
        h1 = self.block1(self.entry(p2))
        # Hierarchical top-down semantic feedback: P4 (40x40) -> P3 (80x80) -> H (160x160)
        s3 = self._up2x(self.sem_4to3(p4), p3.shape[-2:])
        p3_sem = p3 + s3
        s_h = self._up2x(self.sem_3toh(F.relu(p3_sem)), h1.shape[-2:])
        h2 = self.block2(F.relu(h1 + s_h))
        p3_out = p3_sem + self.readout(h2)
        return h2, p3_out


class P2AuxHead(nn.Module):
    """Training-only stride-4 auxiliary head: 1 heatmap + 2 sub-pixel offsets + 4 raw distance logits."""

    def __init__(self, cin: int, mid: int = 32):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(cin, mid, 3, 1, 1, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
        )
        self.heat = nn.Conv2d(mid, 1, 1)
        self.off = nn.Conv2d(mid, 2, 1)
        self.ltrb = nn.Conv2d(mid, 4, 1)
        nn.init.constant_(self.heat.bias, -4.59511985)  # prior p = 0.01
        nn.init.zeros_(self.off.weight)
        nn.init.zeros_(self.off.bias)
        nn.init.zeros_(self.ltrb.weight)
        nn.init.constant_(self.ltrb.bias, 0.54132485)   # softplus(0.5413) ~= 1.0 stride-4 cell (~4 px initial half-size)

    def forward(self, x: torch.Tensor):
        with torch.amp.autocast("cuda", enabled=False):
            y = self.stem(x.float())
            return self.heat(y), self.off(y), self.ltrb(y)


class R18DSPyramid(nn.Module):
    """Native R18 stem and stages with orthogonal (P, D, A) switches; outputs (P3, P4, P5)."""

    out_channels = (128, 256, 512)
    out_strides = (8, 16, 32)

    def __init__(self, variant: str):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"Unknown variant {variant!r}; expected one of {sorted(VARIANTS)}")
        self.variant = variant
        self.phase, self.dual, self.aux = VARIANTS[variant]

        self.stem = nn.Sequential(
            ConvNormLayer(3, 32, 3, 2, act="relu"),
            ConvNormLayer(32, 32, 3, 1, act="relu"),
            ConvNormLayer(32, 64, 3, 1, act="relu"),
            nn.MaxPool2d(3, 2, 1),
        )
        self.p2 = Blocks(64, 64, BasicBlock, 2, 2, "relu")
        self.p3 = Blocks(64, 128, BasicBlock, 2, 3, "relu")
        self.p4 = Blocks(128, 256, BasicBlock, 2, 4, "relu")
        self.p5 = Blocks(256, 512, BasicBlock, 2, 5, "relu")

        if self.phase:
            for stage in (self.p3, self.p4, self.p5):
                stage.blocks[0].short.pool = nn.AvgPool2d(3, 2, 1, count_include_pad=False)

        if self.dual:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(1024)
                self.p5.blocks[1] = P5ReallocBlock(512, C5_INNER)
                self.hr = HighResStream(phase_align=self.phase)
        else:
            self.hr = None

        if self.aux:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(2048)
                self.aux_head = P2AuxHead(H_CH if self.dual else 64)
        else:
            self.aux_head = None

        self.last_aux = None

    def forward(self, image: torch.Tensor):
        p2 = self.p2(self.stem(image))
        p3 = self.p3(p2)
        p4 = self.p4(p3)
        p5 = self.p5(p4)
        aux_in = p2
        if self.hr is not None:
            h, p3 = self.hr(p2, p3, p4)
            aux_in = h
        if self.aux_head is not None and self.training:
            self.last_aux = self.aux_head(aux_in)
        else:
            self.last_aux = None
        return p3, p4, p5

    @torch.no_grad()
    def switch_to_deploy(self):
        """Physically delete the training-only P2 auxiliary head. Idempotent."""
        if self.aux_head is not None:
            del self.aux_head
            self.aux_head = None
        self.last_aux = None
