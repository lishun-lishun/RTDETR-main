"""PhaseConv: convolution on a pair of sampling phases (x0, x1), tied over the phase group Z2.
  e = (x0 + x1) / 2   even part: the content, stable under a one-pixel shift
  o = (x0 - x1) / 2   odd part: the change under a one-pixel shift, i.e. where the target sits inside the sampling cell
  y0 = We * e + Wo * o,   y1 = We * e - Wo * o      (equivalently y0 = A * x0 + B * x1, y1 = A * x1 + B * x0 with A, B = (We +- Wo) / 2)
Wo = We gives two independent phases with shared weights (the phase bank); Wo = 0 gives average-then-convolve (blur pooling).
Exchanging the two inputs exchanges the two outputs. Same number of convolutions as the phase bank, twice the kernels.
PhaseMerge: the bank's output, m = e + P * o with a zero-init 1x1 P; plain averaging keeps only e."""
import torch, torch.nn as nn, torch.nn.functional as F
def split(x): a, b = x.chunk(2); return (a + b) / 2, (a - b) / 2
class PhaseConv2d(nn.Module):
    """phases are stacked along the batch axis: (2B, C, H, W)"""
    def __init__(s, conv):
        super().__init__(); assert conv.groups == 1 and conv.bias is None; s.weight = conv.weight; s.odd = nn.Parameter(conv.weight.detach().clone()); s.stride, s.padding = conv.stride, conv.padding
    def forward(s, x):
        e, o = split(x); e, o = F.conv2d(e, s.weight, None, s.stride, s.padding), F.conv2d(o, s.odd, None, s.stride, s.padding); return torch.cat([e + o, e - o])
class PhaseMerge(nn.Module):
    def __init__(s, c): super().__init__(); s.p = nn.Conv2d(c, c, 1, bias=False); nn.init.zeros_(s.p.weight)
    def forward(s, f): e, o = split(f.flatten(0, 1)); return e + s.p(o)
def convert(module):
    """replace every 3x3 / 1x1 convolution below `module` by PhaseConv2d; returns the number replaced"""
    n = 0
    for k, m in module.named_children():
        if isinstance(m, nn.Conv2d): setattr(module, k, PhaseConv2d(m)); n += 1
        else: n += convert(m)
    return n
