"""T8 variants. All share the original stem and P3/P4/P5 output contract."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.fusion import fuse_conv_bn_eval

from UAV_R18_T_Suite.backbones import R18TPyramid
from ultralytics.nn.modules.block import BasicBlock, ConvNormLayer


def expand(x, scale=2):
    return F.interpolate(x, scale_factor=scale, mode="nearest")


def pool(x):
    return F.avg_pool2d(x, 2, 2)


def center(x):
    """Project onto the zero-mean subspace of each non-overlapping 2x2 cell."""
    return x - expand(pool(x))


class RepTransform(nn.Module):
    """Parallel 3x3, 1x1 and identity before the original first ReLU."""

    def __init__(self, original):
        super().__init__()
        self.main = original
        self.act = original.act
        self.main.act = nn.Identity()
        c = original.conv.in_channels
        self.point = ConvNormLayer(c, c, 1, 1)
        self.skip = nn.BatchNorm2d(c)

    def forward(self, x):
        if hasattr(self, "deploy"):
            return self.act(self.deploy(x))
        return self.act(self.main(x) + self.point(x) + self.skip(x))

    @torch.no_grad()
    def switch_to_deploy(self):
        if hasattr(self, "deploy"):
            return
        # The repository's fuse() can be called before the final model.eval().
        self.eval()
        conv = fuse_conv_bn_eval(self.main.conv, self.main.norm)
        point = fuse_conv_bn_eval(self.point.conv, self.point.norm)
        bn = self.skip
        gain = bn.weight * torch.rsqrt(bn.running_var + bn.eps)
        conv.weight[:, :, 1, 1].add_(point.weight[:, :, 0, 0] + torch.diag(gain))
        conv.bias.add_(point.bias + bn.bias - bn.running_mean * gain)
        self.deploy = conv
        del self.main, self.point, self.skip


class T8Pyramid(R18TPyramid):
    """Change one mechanism at a time relative to the T8 graph."""

    def __init__(self, variant):
        if variant not in {f"V{i}" for i in range(1, 9)}:
            raise ValueError(f"Invalid T8 variant {variant}")
        super().__init__("T8")
        self.variant = variant
        if variant in ("V1", "V2"):
            initial = 1.0 if variant == "V1" else 0.0
            self.gain = nn.ParameterList(
                nn.Parameter(torch.full((1, c, 1, 1), initial)) for c in (128, 256)
            )
        elif variant == "V3":
            self.context = nn.ModuleList(nn.Conv2d(c, c, 1) for c in (128, 256))
            for conv in self.context:
                nn.init.zeros_(conv.weight)
                nn.init.zeros_(conv.bias)
        elif variant == "V4":
            # Pool after the P2 update so that the branch actually receives gradients.
            self.d3 = BasicBlock(64, 128, stride=1, shortcut=False)
        elif variant == "V5":
            self.low = nn.ModuleList()
            for layer, c in ((self.r3, 128), (self.r4, 256)):
                layer.branch2a = ConvNormLayer(c, c // 2, 3, 1, act="relu")
                self.low.append(ConvNormLayer(c, c // 2, 3, 1, act="relu"))
        elif variant == "V7":
            for layer in (self.r3, self.r4):
                layer.branch2a = RepTransform(layer.branch2a)
        elif variant == "V8":
            self.up42 = ConvNormLayer(256, 64, 1, 1)
            self.down23 = ConvNormLayer(64, 128, 3, 2)
            self.down34 = ConvNormLayer(128, 256, 1, 1)

    def stage(self, x, layer, index):
        low = pool(x)
        base = expand(low)
        detail = x - base
        if self.variant == "V1":
            detail = x - self.gain[index] * base
        elif self.variant == "V3":
            detail = detail * expand(2 * self.context[index](low).sigmoid())
        hidden = layer.branch2a(detail)
        if self.variant == "V5":
            hidden = torch.cat((hidden, expand(self.low[index](low))), dim=1)
        update = layer.branch2b(hidden)
        if self.variant == "V6":
            update = center(update)
        out = layer.act(x + update)
        if self.variant == "V2":
            # Pool the transformed residual, not the identically zero cell mean of detail.
            low = low + self.gain[index].tanh() * pool(update)
        return out, low

    def forward(self, image):
        h = self.h0(image)
        if self.variant == "V4":
            h = self.r2.act(h + self.r2.branch2b(self.r2.branch2a(center(h))))
            x = self.d3(pool(h))
        elif self.variant == "V8":
            # One unrolled P4 -> P2 -> P3 -> P4 pass. Use r2 and d4 only once.
            x = self.d3(h)
            u = self.d4(pool(x))
            refined = self.r2(F.relu(h + expand(self.up42(u), 4)))
            x = F.relu(x + self.down23(refined))
        else:
            x = self.d3(self.r2(h))
        p3, low3 = self.stage(x, self.r3, 0)
        if self.variant == "V8":
            u = F.relu(u + self.down34(low3))
        else:
            u = self.d4(low3)
        p4, low4 = self.stage(u, self.r4, 1)
        return p3, p4, self.f5(low4)
