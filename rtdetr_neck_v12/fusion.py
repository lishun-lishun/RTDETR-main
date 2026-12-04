"""Constrained cross-scale operations for the P3/P4 interface."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.fusion import fuse_conv_bn_eval, fuse_conv_bn_weights


class BoundedRepC3(nn.Module):
    """N21. Use ReLU(C+L) - ReLU(C-L) as the signed detail bypass."""

    def __init__(self, c1, c2, n=3, e=0.5):
        super().__init__()
        from ultralytics.nn.modules.block import RepC3

        if c1 % 2:
            raise ValueError("BoundedRepC3 expects equal coarse and lateral widths")
        # Consume the parent's random draws so the following layers stay paired.
        base = RepC3(c1, c2, n, e)
        self.weight = base.cv1.conv.weight
        self.coarse_bn, self.lateral_bn = base.cv1.bn, base.cv2.bn
        self.m, self.cv3 = base.m, base.cv3

    def forward(self, x):
        if hasattr(self, "packed"):
            plus, minus = F.relu(self.packed(x)).chunk(2, dim=1)
        else:
            coarse, lateral = x.chunk(2, dim=1)
            wc, wl = self.weight.chunk(2, dim=1)
            c = self.coarse_bn(F.conv2d(coarse, wc))
            l = self.lateral_bn(F.conv2d(lateral, wl))
            plus, minus = F.relu(c + l), F.relu(c - l)
        return self.cv3(self.m(plus) + (plus - minus))

    @torch.no_grad()
    def switch_to_deploy(self):
        if hasattr(self, "packed"):
            return self
        wc, wl = self.weight.chunk(2, dim=1)
        c, l = self.coarse_bn, self.lateral_bn
        wc, bc = fuse_conv_bn_weights(wc, None, c.running_mean, c.running_var, c.eps, c.weight, c.bias)
        wl, bl = fuse_conv_bn_weights(wl, None, l.running_mean, l.running_var, l.eps, l.weight, l.bias)
        rows, cols = self.weight.shape[:2]
        self.packed = nn.Conv2d(cols, 2 * rows, 1).to(self.weight).requires_grad_(False)
        self.packed.weight.copy_(torch.cat((torch.cat((wc, wl), 1), torch.cat((wc, -wl), 1))))
        self.packed.bias.copy_(torch.cat((bc + bl, bc - bl)))
        del self.weight, self.coarse_bn, self.lateral_bn
        return self


class NullSpaceDown(nn.Module):
    """N22. The last detail_channels linear filters annihilate nearest 2x copies."""

    def __init__(self, c1, c2, detail_channels=64):
        super().__init__()
        from ultralytics.nn.modules.conv import Conv

        if not 0 < detail_channels < c2:
            raise ValueError("NullSpaceDown requires both free and constrained channels")
        base = Conv(c1, c2, 3, 2)
        self.bn, self.act = base.bn, base.act
        weight = base.conv.weight.detach()
        self.free = nn.Parameter(weight[:-detail_channels].clone())
        self.detail = nn.Parameter(weight[-detail_channels:].flatten(2)[:, :, [1, 3, 4, 5, 7]])

    def kernel(self):
        # At stride 2 with padding 1, a 3x3 footprint intersects four nearest
        # cells (1, 2, 2, 4 positions). Each cell has independent zero sum.
        a, b, c, d, e = self.detail.unbind(-1)
        constrained = torch.stack((torch.zeros_like(a), a, -a, b, c, d, -b, e, -c - d - e), dim=-1)
        return torch.cat((self.free, constrained.unflatten(-1, (3, 3))))

    def forward(self, x):
        if hasattr(self, "conv"):
            return self.act(self.conv(x))
        return self.act(self.bn(F.conv2d(x, self.kernel(), stride=2, padding=1)))

    @torch.no_grad()
    def switch_to_deploy(self):
        if not hasattr(self, "conv"):
            weight = self.kernel()
            conv = nn.Conv2d(weight.size(1), weight.size(0), 3, 2, 1, bias=False).to(weight)
            conv.weight.copy_(weight)
            self.conv = fuse_conv_bn_eval(conv.eval(), self.bn.eval()).requires_grad_(False)
            del self.free, self.detail, self.bn
        return self


class MomentUpsample(nn.Module):
    """N23. Preserve cell means and reconstruct affine fields on the interior."""

    def __init__(self, channels):
        super().__init__()
        # Each child is at (+/-1/4, +/-1/4) in parent-grid units, in
        # pixel_shuffle order. Central differences give the affine part.
        delta = torch.tensor([0., 1., 0.])
        slope = torch.tensor([-1., 0., 1.])
        curve = torch.tensor([1., -2., 1.])
        sx = torch.tensor([-1., 1., -1., 1.])[:, None, None]
        sy = torch.tensor([-1., -1., 1., 1.])[:, None, None]
        base = torch.outer(delta, delta) + (sx * torch.outer(delta, slope) + sy * torch.outer(slope, delta)) / 8
        # Six spatial modes have zero sum and first moments. Three independent
        # phase contrasts make the learned correction sum to zero per cell.
        modes = [torch.outer(a, b) for a, b in (
            (delta, curve), (curve, delta), (slope, slope),
            (slope, curve), (curve, slope), (curve, curve),
        )]
        self.register_buffer("base", base)
        self.register_buffer("basis", torch.stack(modes))
        self.detail = nn.Parameter(torch.zeros(channels, 3, len(modes)))

    def kernel(self):
        x, y, xy = (self.detail[..., None, None] * self.basis).sum(2).unbind(1)
        residual = torch.stack((-x - y + xy, x - y - xy, -x + y - xy, x + y + xy), dim=1)
        return (self.base + residual).reshape(-1, 1, 3, 3)

    def forward(self, x):
        if hasattr(self, "conv"):
            phases = self.conv(x)
        else:
            padded = F.pad(x, (1, 1, 1, 1), mode="replicate")
            phases = F.conv2d(padded, self.kernel(), groups=x.size(1))
        return F.pixel_shuffle(phases, 2)

    @torch.no_grad()
    def switch_to_deploy(self):
        if not hasattr(self, "conv"):
            channels = self.detail.size(0)
            self.conv = nn.Conv2d(channels, 4 * channels, 3, padding=1, groups=channels,
                                  padding_mode="replicate", bias=False).to(self.detail).requires_grad_(False)
            self.conv.weight.copy_(self.kernel())
            del self.base, self.basis, self.detail
        return self


class ProjectedRepC3(nn.Module):
    """N24 inference block. Each scale arrives projected to both RepC3 arms."""

    def __init__(self, upsample, block):
        super().__init__()
        self.upsample = upsample
        self.bounded = isinstance(block, BoundedRepC3)
        self.act = nn.ReLU() if self.bounded else block.cv1.act
        self.m, self.cv3 = block.m, block.cv3

    def forward(self, inputs):
        coarse, lateral = inputs
        first, second = self.act(self.upsample(coarse) + lateral).chunk(2, dim=1)
        bypass = first - second if self.bounded else second
        return self.cv3(self.m(first) + bypass)
