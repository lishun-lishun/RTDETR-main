"""The two new modules of ContextRefine_Suite.

M2  STC  Scene-Token Context (neck). M learned scene queries read the AIFI output (the only globally mixed level, P5 20x20)
         by cross-attention and become M scene tokens. Each position of two fusion outputs of the top-down path (layer 14,
         P4 40x40, and layer 19, X3 = P3 80x80) then attends over these M tokens and adds the result through a zero-initialised
         projection. P4/P3 positions thus see the whole frame through M tokens at O(HW * M) cost, instead of only the
         upsampled value of their P5 parent cell.

M3  PAR  Pixel-Anchored Refinement (decoder). After the last decoder layer, every query re-reads the 640 network input
         (RGB) on a 16x16 grid centred on its box. The window follows the box (2x its size per axis) but never shrinks below
         16 px nor grows above 128 px, so a 4 px target is read on a fixed 1 px grid. A small CNN on the contrast-normalised
         patch, plus the query embedding and the box geometry, predicts a residual for the box (centre in window units,
         log width/height) and for the class logit. The output layer is zero-initialised and the whole residual is multiplied
         by a fixed size gate g(s) = 1 / (1 + (s / 48 px)^4), so boxes of 64 px or more are left (almost) untouched.
         The refined box/score is an extra, final decoder output; the native layers stay as auxiliary outputs. Only the K
         queries with the highest last-layer score are refined (K = 100; plus every denoising query in training), the others
         keep their last-layer box and score: on DUT 99.5% of the images hold one target.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ContextInject(nn.Module):
    """x + O(attn(Q x, K t, V t)) for a feature map x (B, C, H, W) and scene tokens t (B, M, C). O is zero-initialised."""

    def __init__(self, c=256, d=128, heads=4):
        super().__init__()
        self.h, self.d = heads, d
        self.q = nn.Conv2d(c, d, 1)
        self.kv = nn.Linear(c, 2 * d)
        self.o = nn.Conv2d(d, c, 1)
        nn.init.zeros_(self.o.weight)
        nn.init.zeros_(self.o.bias)

    def forward(self, x, t):
        b, _, hh, ww = x.shape
        dh = self.d // self.h
        q = self.q(x).view(b, self.h, dh, hh * ww).transpose(2, 3)  # (B, h, N, dh)
        k, v = self.kv(t).view(b, -1, 2, self.h, dh).permute(2, 0, 3, 1, 4)  # each (B, h, M, dh)
        ctx = F.scaled_dot_product_attention(q, k.to(q.dtype), v.to(q.dtype))  # (B, h, N, dh)
        return x + self.o(ctx.transpose(2, 3).reshape(b, self.d, hh, ww))


class SceneContext(nn.Module):
    """M2. `tokens` runs on the AIFI output, `inject[str(layer)]` on the outputs of the listed neck layers."""

    def __init__(self, c=256, m=16, heads=8, d=128, inject_heads=4, sites=(14, 19)):
        super().__init__()
        self.sites = tuple(int(i) for i in sites)
        self.query = nn.Parameter(torch.randn(m, c) * 0.02)
        self.read = nn.MultiheadAttention(c, heads, batch_first=True)
        self.n1 = nn.LayerNorm(c)
        self.ffn = nn.Sequential(nn.Linear(c, 2 * c), nn.GELU(), nn.Linear(2 * c, c))
        self.n2 = nn.LayerNorm(c)
        self.inject = nn.ModuleDict({str(i): ContextInject(c, d, inject_heads) for i in self.sites})

    def tokens(self, f5):
        t = f5.flatten(2).transpose(1, 2)  # (B, 400, C)
        q = self.query.to(t.dtype).expand(len(t), -1, -1)
        z = self.n1(q + self.read(q, t, t, need_weights=False)[0])
        return self.n2(z + self.ffn(z))


def size_gate(s_px, knee=48.0):
    return 1.0 / (1.0 + (s_px / knee) ** 4)


class PixelAnchoredRefine(nn.Module):
    """M3 head. Inputs: image (B, 3, H, W) in [0, 1], boxes (B, N, 4) normalised cxcywh (detached), query embeddings (B, N, C),
    class logits (B, N, nc). Returns refined boxes and logits; identical to the inputs while `out` is zero."""

    def __init__(self, c=256, nc=1, grid=16, alpha=2.0, floor_px=16.0, cap_px=128.0, knee_px=48.0, width=32):
        super().__init__()
        if grid % 4:
            raise ValueError("grid must be a multiple of 4")
        self.grid, self.alpha, self.floor_px, self.cap_px, self.knee_px, self.nc = grid, alpha, floor_px, cap_px, knee_px, nc
        w2 = 2 * width
        self.cnn = nn.Sequential(  # no normalisation layer: the patch is contrast-normalised and the output layer starts at zero
            nn.Conv2d(3, width, 3, 1, 1), nn.ReLU(inplace=True),
            nn.Conv2d(width, w2, 3, 2, 1), nn.ReLU(inplace=True),
            nn.Conv2d(w2, w2, 3, 2, 1), nn.ReLU(inplace=True))
        self.fc = nn.Linear(w2 * (grid // 4) ** 2, c)
        self.qproj = nn.Linear(c, c)
        self.geo = nn.Linear(7 + nc, c)
        self.mlp = nn.Sequential(nn.ReLU(inplace=True), nn.Linear(c, c), nn.ReLU(inplace=True))
        self.out = nn.Linear(c, 4 + nc)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        t = (torch.arange(grid, dtype=torch.float32) + 0.5) / grid - 0.5
        self.register_buffer("t", t, persistent=False)

    def patches(self, image, box):
        """(B*N, 3, g, g) samples of `image` and the window size in pixels (B, N, 2)."""
        b, n, _ = box.shape
        W, H = float(image.shape[-1]), float(image.shape[-2])  # Python scalars: no host-to-device copy in the forward
        wh_px = torch.stack([box[..., 2] * W, box[..., 3] * H], -1)
        win = (self.alpha * wh_px).clamp(self.floor_px, self.cap_px)  # (B, N, 2) pixels
        t = self.t
        gx = box[..., 0:1] + t * (win[..., 0:1] / W)  # (B, N, g)
        gy = box[..., 1:2] + t * (win[..., 1:2] / H)
        grid = torch.stack(torch.broadcast_tensors(gx[..., None, :], gy[..., :, None]), -1)  # (B, N, g, g, 2): x varies along the last g
        grid = (grid * 2 - 1).view(b, n * self.grid, self.grid, 2)
        p = F.grid_sample(image.float(), grid, mode="bilinear", padding_mode="border", align_corners=False)  # (B, 3, N*g, g)
        p = p.view(b, 3, n, self.grid, self.grid).transpose(1, 2).reshape(b * n, 3, self.grid, self.grid)
        return p, wh_px, win

    def forward(self, image, box, query, logit):
        dtype = box.dtype
        box = box.float()
        b, n, _ = box.shape
        p, wh_px, win = self.patches(image, box)
        mean = p.mean((2, 3), keepdim=True)
        p = (p - mean) / (p.std((1, 2, 3), keepdim=True) + 0.02)  # local contrast normalisation (illumination-free)
        f = self.fc(self.cnn(p.to(query.dtype)).flatten(1)).view(b, n, -1)
        geo = torch.cat([(wh_px.clamp_min(1e-3) / win).log(), (wh_px / 16.0).clamp_min(1e-3).log(), mean.view(b, n, 3) * 2 - 1,
                         logit.float()], -1)
        h = self.mlp(f + self.qproj(query) + self.geo(geo.to(query.dtype)))
        d = self.out(h).float()
        g = size_gate(wh_px.prod(-1, keepdim=True).sqrt(), self.knee_px)  # (B, N, 1)
        shift = 0.5 * torch.tanh(d[..., :2]) * win
        cxcy = box[..., :2] + g * torch.stack([shift[..., 0] / float(image.shape[-1]), shift[..., 1] / float(image.shape[-2])], -1)
        wh = box[..., 2:] * torch.exp(g * math.log(2.0) * torch.tanh(d[..., 2:4]))
        new_box = torch.cat([cxcy, wh], -1).clamp(0.0, 1.0)
        new_logit = logit.float() + g * d[..., 4:]
        return new_box.to(dtype), new_logit.to(logit.dtype)
