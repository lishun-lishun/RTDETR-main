"""Neck-only graph edits. Reuse every initialized B4 parameter, including both RepC3 paths."""
import torch
from torch import nn
from torch.nn import functional as F

from .specs import CANDIDATES


def expand(x):
    return F.interpolate(x, scale_factor=2, mode="nearest")


def mean(x):
    return F.avg_pool2d(x, 2, 2)


class Detail(nn.Module):
    def forward(self, x):
        return x - expand(mean(x))


class CellFusion(nn.Module):
    """The native projection is the second input. Route only its context through the coarse branch."""

    def __init__(self, block, mode):
        super().__init__()
        self.mode = mode
        self.cv1, self.cv2, self.m, self.cv3 = block.cv1, block.cv2, block.m, block.cv3

    def forward(self, pair):
        context, native = pair
        if self.mode == "N01":
            full = torch.cat((expand(context), native), 1)
            return native + self.cv3(self.m(self.cv1(full)) + self.cv2(full))

        summary = mean(native)
        if self.mode == "N03":
            summary = F.max_pool2d(native, 2, 2) - summary
        coarse = torch.cat((context, summary), 1)
        if self.mode == "N05":
            # Two spatial convolutions on the parent grid; only the final one sees the child grid.
            latent = self.m[1](self.m[0](self.cv1(coarse)))
            local = self.cv2(torch.cat((expand(context), native), 1))
            return native + self.cv3(self.m[2](expand(latent) + local))
        update = self.cv3(self.m(self.cv1(coarse)) + self.cv2(coarse))
        if self.mode == "N04":
            return native * expand(2 * torch.sigmoid(update))
        return native + expand(update)


def replace(layers, idx, new):
    old = layers[idx]
    new.i, new.f, new.type = old.i, old.f, type(new).__name__
    new.np = sum(p.numel() for p in new.parameters())
    layers[idx] = new


def adapt_b4_neck(layers, save, code):
    """Invoked once after the native graph is built, before EMA, optimizer and stride discovery."""
    if code not in CANDIDATES:
        raise ValueError(f"Unknown B4 neck {code}")
    if (len(layers) != 23 or type(layers[0]).__name__ != "B4_FullStage1_S3"
            or list(layers[-1].f) != [15, 18, 21]):
        raise ValueError("Expected the original 23-layer B4 RT-DETR graph")
    for end in ((10, 15) if code == "N06" else (15,)):
        block = layers[end]
        if (list(layers[end-1].f) != [-2, -1] or not isinstance(layers[end-3], nn.Upsample)
                or type(block).__name__ != "RepC3" or len(block.m) != 3):
            raise ValueError(f"Unexpected B4 fusion at layer {end}")
        # Keep graph indices stable. Identity 14 (or 9) forwards the original pair without concatenating.
        replace(layers, end - 3, nn.Identity())
        replace(layers, end - 1, nn.Identity())
        replace(layers, end, CellFusion(block, code))
    if code in ("N07", "N08"):
        # The decoder still sees enriched F3. PAN receives only native X3 or its zero-mean detail.
        if code == "N08":
            replace(layers, 16, nn.Sequential(Detail(), layers[16]))
        layers[16].f = 13
        if 13 not in save:
            save.append(13)
