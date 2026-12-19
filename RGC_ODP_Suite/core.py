"""RGC-R18 (Backbone) and ODP-CCFM (Neck) in-place attachment on native RT-DETR-R18.

Causal Motivation (verified on both E0 and B1 over 2,600 val images, zero test access):
1. RGC-R18 (Backbone Stage 3 @ 80x80 & Stage 4 @ 40x40):
   Distant (>80 px) tokens of S4 carry >85% of S4's +4.7~+8.7 AP50:95 contribution on <16 px UAVs and hold the highest
   effective rank in the network (38.8-52.8), yet native R18 has only local 3x3 blocks in S3/S4 and crushes effective
   rank by ~78% (down to ~10) at Layer 8 before AIFI. RGC pools deterministic 8x8=64 regional scene prototypes, exchanges
   global scene layout on S4 via 2D-pos MHSA, and calibrates every S3/S4 pixel via contrastive scene residual + gate.
   Native Stem + MaxPool2d(3,2,1) (+152% <8px contrast boost) and S2/S5 BasicBlocks remain 100% untouched.

2. ODP-CCFM (Neck Layer 8 S4->AIFI Bridge + Layer 14 Y4 & Layer 19 X3 Orthogonal Dual-Path Fusion):
   Native CCFM RepC3(e=0.5) lacks a lateral residual bypass and collapses actual Decoder memory M3/M4 effective rank
   from 24.5/52.8 down to 1.8-3.2. ODP-CCFM:
   (a) bridges 2x2-pooled S4 directly into Layer 8 before AIFI (0 extra tokens);
   (b) extracts signed zero-DC fine lateral geometry (F - AvgPool3x3(F)) via a compact 64-ch inverted-bottleneck DW3x3
       branch and projects it strictly orthogonal (<G_perp, H_sem> == 0) to RepC3 semantic output H_sem at Y4 and X3;
   (c) applies training-only 4-group structured coarse-path dropout (p=0.05 at Y4, p=0.12 at X3; 0 inference cost).

In-place subclass attachment preserves 100% of all 533 native parameter keys and bit-identical initial values.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from SubStride_Suite.core import isolated_rng
from ultralytics.nn.modules.block import Blocks, ConvNormLayer, RepC3
from ultralytics.nn.modules.conv import Conv, Concat
from ultralytics.nn.modules.head import RTDETRDecoder
from ultralytics.nn.tasks import RTDETRDetectionModel

S3_IDX, S4_IDX = 5, 6
PROJ_S5_IDX = 8
Y4_CAT_IDX, Y4_REP_IDX = 13, 14
X3_CAT_IDX, X3_REP_IDX = 18, 19

DEFAULTS = dict(
    rgc=False,          # Backbone S3 + S4 Regional-Grid Global Scene Calibration
    odp=False,          # Neck S4->AIFI High-Rank Bridge + Y4/X3 Orthogonal Dual-Path RepC3
    grid=8,             # GxG = 8x8 = 64 regional scene tokens (exact divisor of 80 & 40 at 640, 32 & 16 at 256)
    s4_heads=4,         # MHSA heads on S4 regional prototypes
    geo_ch=64,          # Hidden channels of compact zero-DC geometric branch in ODPRepC3
    drop_y4=0.05,       # Training-only 4-group coarse drop probability at Y4 (40x40)
    drop_x3=0.12,       # Training-only 4-group coarse drop probability at X3 (80x80)
    drop_groups=4,      # Number of coarse channel groups for structured dropout
)


def settings(cfg):
    cfg = dict(DEFAULTS, **(cfg or {}))
    unknown = set(cfg) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown RGC_ODP keys: {sorted(unknown)}")
    if not (cfg["rgc"] or cfg["odp"]):
        raise ValueError("Enable at least one of rgc or odp; use the native model otherwise")
    if cfg["grid"] not in (4, 8) or cfg["s4_heads"] < 1 or cfg["geo_ch"] < 16:
        raise ValueError("Invalid grid, s4_heads or geo_ch")
    if not (0.0 <= cfg["drop_y4"] < 0.5 and 0.0 <= cfg["drop_x3"] < 0.5) or 256 % cfg["drop_groups"] != 0:
        raise ValueError("Invalid coarse dropout configuration")
    return cfg


def build_2d_sincos_pos(grid_size: int, dim: int) -> torch.Tensor:
    """Deterministic fixed 2D sine-cosine positional embedding (1, G*G, dim)."""
    if dim % 4 != 0:
        raise ValueError(f"Positional embedding dim must be divisible by 4, got {dim}")
    y, x = torch.meshgrid(
        torch.arange(grid_size, dtype=torch.float32),
        torch.arange(grid_size, dtype=torch.float32),
        indexing="ij",
    )
    omega = torch.arange(dim // 4, dtype=torch.float32) / (dim // 4)
    omega = 1.0 / (100.0 ** omega)
    out_x = x.reshape(-1, 1) * omega.reshape(1, -1)
    out_y = y.reshape(-1, 1) * omega.reshape(1, -1)
    pe = torch.cat([out_x.sin(), out_x.cos(), out_y.sin(), out_y.cos()], dim=-1)
    return pe.unsqueeze(0)


class ConvNormGroups(ConvNormLayer):
    """ConvNormLayer supporting depthwise/grouped conv while remaining natively fusable by RTDETRDetectionModel.fuse()."""

    def __init__(self, ch_in, ch_out, kernel_size, stride, groups=1, padding=None, bias=False, act=None):
        super().__init__(ch_in, ch_out, kernel_size, stride, padding=padding, bias=bias, act=act)
        if groups != 1:
            p = (kernel_size - 1) // 2 if padding is None else padding
            self.conv = nn.Conv2d(ch_in, ch_out, kernel_size, stride, padding=p, groups=groups, bias=bias)


def _deterministic_grid_pool(x: torch.Tensor, g: int) -> torch.Tensor:
    """Exact integer-divisor 2D average pooling to (g, g), 100% deterministic on CUDA."""
    _, _, h, w = x.shape
    if h % g != 0 or w % g != 0:
        raise ValueError(f"Feature map ({h}, {w}) must be divisible by regional grid {g}")
    kh, kw = h // g, w // g
    return F.avg_pool2d(x, kernel_size=(kh, kw), stride=(kh, kw))


# ---------------------------------------------------------------- Backbone: RGC-R18


class S3RegionalCalibrator(nn.Module):
    """Zero-5D-permute Regional Scene Calibration for Stage 3 (128ch, 80x80 @ 640)."""

    def __init__(self, c: int = 128, grid: int = 8):
        super().__init__()
        d = c // 2
        self.grid = grid
        self.scale = d ** -0.5
        self.q_proj = ConvNormLayer(c, d, kernel_size=1, stride=1, act=None)
        self.k_proj = ConvNormLayer(c, d, kernel_size=1, stride=1, act="relu")
        self.v_proj = ConvNormLayer(d, d, kernel_size=1, stride=1, act=None)
        self.inh_gate = nn.Conv2d(d, d, kernel_size=1, stride=1, bias=True)
        nn.init.zeros_(self.inh_gate.weight)
        nn.init.constant_(self.inh_gate.bias, 1.0)
        self.out_proj = ConvNormLayer(d, c, kernel_size=1, stride=1, act=None)
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))

    def switch_to_deploy(self):
        if self.gamma is not None and hasattr(self.out_proj, "norm"):
            g = self.gamma.detach().view(-1)
            self.out_proj.norm.weight.data.mul_(g)
            self.out_proj.norm.bias.data.mul_(g)
            self.gamma = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        q = self.q_proj(x)
        r = _deterministic_grid_pool(self.k_proj(x), self.grid)
        v = self.v_proj(r)
        qf = q.flatten(2).transpose(1, 2).contiguous()  # (B, H*W, d)
        rf = r.flatten(2).contiguous()                  # (B, G*G, d) -> (B, d, G*G)
        vf = v.flatten(2).contiguous()                  # (B, d, G*G)
        attn = (torch.bmm(qf, rf) * self.scale).softmax(dim=-1)
        c_scene = torch.bmm(vf, attn.transpose(1, 2).contiguous()).reshape(b, -1, h, w)
        z = (q - c_scene) * torch.sigmoid(self.inh_gate(c_scene))
        res = self.out_proj(z)
        return x + (self.gamma * res if self.gamma is not None else res)


class S4RegionalMHSACalibrator(nn.Module):
    """2D-Positional MHSA Regional Scene Dictionary + Pixel Cross-Calibration for Stage 4 (256ch, 40x40 @ 640)."""

    def __init__(self, c: int = 256, grid: int = 8, heads: int = 4):
        super().__init__()
        d = c // 2
        if d % heads != 0:
            raise ValueError(f"d={d} must be divisible by heads={heads}")
        self.d = d
        self.grid = grid
        self.n_tok = grid * grid
        self.heads = heads
        self.hd = d // heads
        self.scale = self.hd ** -0.5

        self.q_local = ConvNormLayer(c, d, kernel_size=1, stride=1, act=None)
        self.proto_proj = ConvNormLayer(c, d, kernel_size=1, stride=1, act="relu")
        self.register_buffer("pos2d", build_2d_sincos_pos(grid, d), persistent=False)

        self.norm1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=True)
        self.proj_p = nn.Linear(d, d, bias=True)

        self.kv_scene = nn.Linear(d, 2 * d, bias=False)
        self.inh_gate = nn.Conv2d(d, d, kernel_size=1, stride=1, bias=True)
        nn.init.zeros_(self.inh_gate.weight)
        nn.init.constant_(self.inh_gate.bias, 1.0)

        self.out_conv = ConvNormLayer(d, c, kernel_size=3, stride=1, padding=1, act=None)
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))

    def switch_to_deploy(self):
        if self.gamma is not None and hasattr(self.out_conv, "norm"):
            g = self.gamma.detach().view(-1)
            self.out_conv.norm.weight.data.mul_(g)
            self.out_conv.norm.bias.data.mul_(g)
            self.gamma = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        ql = self.q_local(x)
        r = _deterministic_grid_pool(self.proto_proj(x), self.grid)
        p = r.flatten(2).transpose(1, 2).contiguous() + self.pos2d.to(dtype=x.dtype, device=x.device)

        pn = self.norm1(p)
        qkv = self.qkv(pn).reshape(b, self.n_tok, 3, self.heads, self.hd).permute(2, 0, 3, 1, 4).contiguous()
        qp, kp, vp = qkv[0], qkv[1], qkv[2]
        attn_p = (torch.matmul(qp, kp.transpose(-2, -1).contiguous()) * self.scale).softmax(dim=-1)
        p = p + self.proj_p(torch.matmul(attn_p, vp).transpose(1, 2).contiguous().reshape(b, self.n_tok, self.d))

        kv_s = self.kv_scene(p).reshape(b, self.n_tok, 2, self.heads, self.hd).permute(2, 0, 3, 1, 4).contiguous()
        ks, vs = kv_s[0], kv_s[1]
        qx = ql.reshape(b, self.heads, self.hd, h * w).permute(0, 1, 3, 2).contiguous()
        attn_x = (torch.matmul(qx, ks.transpose(-2, -1).contiguous()) * self.scale).softmax(dim=-1)
        c_scene = torch.matmul(attn_x, vs).permute(0, 1, 3, 2).contiguous().reshape(b, self.d, h, w)

        z = (ql - c_scene) * torch.sigmoid(self.inh_gate(c_scene))
        res = self.out_conv(z)
        return x + (self.gamma * res if self.gamma is not None else res)


class RGCBlocks(Blocks):
    """In-place subclass of Ultralytics `Blocks` keeping `blocks.*` parameter names 100% unchanged."""

    def forward(self, x):
        return self.rgc(super().forward(x))


# ---------------------------------------------------------------- Neck: ODP-CCFM


class S4BridgedConv(Conv):
    """In-place subclass of Layer 8 `Conv` (512->256) adding pooled high-rank S4 (256->256) before AIFI."""

    def switch_to_deploy(self):
        if self.s4_gamma is not None and hasattr(self.s4_proj, "norm"):
            g = self.s4_gamma.detach().view(-1)
            self.s4_proj.norm.weight.data.mul_(g)
            self.s4_proj.norm.bias.data.mul_(g)
            self.s4_gamma = None

    def _s4_term(self, s4: torch.Tensor) -> torch.Tensor:
        b4 = self.s4_proj(F.avg_pool2d(s4, kernel_size=2, stride=2))
        return self.s4_gamma * b4 if self.s4_gamma is not None else b4

    def forward(self, inputs):
        s5, s4 = inputs[0], inputs[1]
        return self.act(self.bn(self.conv(s5))) + self._s4_term(s4)

    def forward_fuse(self, inputs):
        s5, s4 = inputs[0], inputs[1]
        return self.act(self.conv(s5)) + self._s4_term(s4)


class TuplePack(nn.Module):
    """Zero-copy replacement for Concat passing (u_coarse, f_fine) directly into ODPRepC3."""

    def forward(self, inputs):
        return (inputs[0], inputs[1])


class ODPRepC3(RepC3):
    """In-place subclass of `RepC3` preserving `cv1/cv2/cv3/m` weights while adding an algebraically orthogonal
    zero-DC fine geometric highway (<G_perp, H_sem> == 0) + training-only 4-group structured coarse-path dropout.

    Scalar `odp_alpha` (1,1,1,1) commutes strictly with the inner-product projection, so folding `odp_alpha` into
    `odp_geo_up.norm` at deploy time preserves exact orthogonality AND exact numerical equivalence!
    """

    def switch_to_deploy(self):
        if self.odp_alpha is not None and hasattr(self.odp_geo_up, "norm"):
            a = float(self.odp_alpha.detach().item())
            self.odp_geo_up.norm.weight.data.mul_(a)
            self.odp_geo_up.norm.bias.data.mul_(a)
            self.odp_alpha = None

    def forward(self, inputs):
        u, f = inputs[0], inputs[1]
        if self.training and self.odp_drop_p > 0.0:
            b, c, h, w = u.shape
            keep = 1.0 - self.odp_drop_p
            mask = (torch.rand((b, self.odp_groups, 1, 1, 1), device=u.device, dtype=u.dtype) < keep).to(u.dtype) / keep
            u = (u.reshape(b, self.odp_groups, c // self.odp_groups, h, w) * mask).reshape(b, c, h, w)

        h_sem = super().forward(torch.cat([u, f], dim=1))
        f_detail = f - F.avg_pool2d(f, kernel_size=3, stride=1, padding=1, count_include_pad=False)
        g = self.odp_geo_up(self.odp_geo_dw(self.odp_geo_down(f_detail)))

        # Zero-copy native-dtype Gram-Schmidt orthogonalization via channel mean (O(1), FP16-safe)
        proj = (g * h_sem).mean(dim=1, keepdim=True) / (h_sem.square().mean(dim=1, keepdim=True) + 1e-6)
        g_perp = g - proj * h_sem

        if getattr(self, "odp_keep_diag", False):
            self.odp_last_state = dict(h_sem=h_sem.detach(), g_perp=g_perp.detach())

        return h_sem + (self.odp_alpha * g_perp if self.odp_alpha is not None else g_perp)


class RGCODPModel(RTDETRDetectionModel):
    """Native RTDETRDetectionModel tagged with `rgc_odp_cfg` metadata (uses unchanged native RTDETRDetectionLoss)."""


def _attach_rgc(model: RTDETRDetectionModel, cfg: dict):
    s3, s4 = model.model[S3_IDX], model.model[S4_IDX]
    if type(s3) is not Blocks or type(s4) is not Blocks:
        raise TypeError(f"Expected native Blocks at layers {S3_IDX} and {S4_IDX}")
    s3_cal = S3RegionalCalibrator(c=128, grid=cfg["grid"])
    s4_cal = S4RegionalMHSACalibrator(c=256, grid=cfg["grid"], heads=cfg["s4_heads"])
    s3.__class__ = RGCBlocks
    s3.rgc = s3_cal
    s4.__class__ = RGCBlocks
    s4.rgc = s4_cal


def _attach_odp(model: RTDETRDetectionModel, cfg: dict):
    L = model.model
    p5 = L[PROJ_S5_IDX]
    if type(p5) is not Conv or p5.conv.in_channels != 512 or p5.conv.out_channels != 256:
        raise TypeError(f"Expected native Conv(512->256) at layer {PROJ_S5_IDX}")
    for cat_i, rep_i in ((Y4_CAT_IDX, Y4_REP_IDX), (X3_CAT_IDX, X3_REP_IDX)):
        if type(L[cat_i]) is not Concat or type(L[rep_i]) is not RepC3:
            raise TypeError(f"Expected native Concat+RepC3 at layers {cat_i}, {rep_i}")

    # 1. Layer 8: S4 -> AIFI high-rank bridge (layer 6 is already in model.save for layer 12)
    s4_proj = ConvNormLayer(256, 256, kernel_size=1, stride=1, act=None)
    s4_gamma = nn.Parameter(torch.zeros(1, 256, 1, 1))
    p5.__class__ = S4BridgedConv
    p5.s4_proj = s4_proj
    p5.s4_gamma = s4_gamma
    p5.f = [-1, S4_IDX]
    if S4_IDX not in model.save:
        model.save = sorted(set(model.save) | {S4_IDX})

    # 2. Layer 13-14 (Y4) and Layer 18-19 (X3): TuplePack + ODPRepC3
    for cat_i, rep_i, drop_p in (
        (Y4_CAT_IDX, Y4_REP_IDX, cfg["drop_y4"]),
        (X3_CAT_IDX, X3_REP_IDX, cfg["drop_x3"]),
    ):
        old_cat = L[cat_i]
        tp = TuplePack()
        for k in ("i", "f", "type", "np"):
            setattr(tp, k, getattr(old_cat, k))
        L[cat_i] = tp

        rep = L[rep_i]
        c_geo = cfg["geo_ch"]
        g_down = ConvNormLayer(256, c_geo, kernel_size=1, stride=1, padding=0, act="relu")
        g_dw = ConvNormGroups(c_geo, c_geo, kernel_size=3, stride=1, groups=c_geo, act="relu")
        g_up = ConvNormLayer(c_geo, 256, kernel_size=1, stride=1, padding=0, act=None)
        alpha = nn.Parameter(torch.zeros(1, 1, 1, 1))

        rep.__class__ = ODPRepC3
        rep.odp_drop_p = float(drop_p)
        rep.odp_groups = int(cfg["drop_groups"])
        rep.odp_geo_down = g_down
        rep.odp_geo_dw = g_dw
        rep.odp_geo_up = g_up
        rep.odp_alpha = alpha


def attach(model: RTDETRDetectionModel, cfg: dict, seed: int = 0) -> dict:
    """Attach RGC-R18 and/or ODP-CCFM in place; verify 100% of native parameters stay untouched and bit-identical."""
    cfg = settings(cfg)
    head = model.model[-1]
    if type(model) is not RTDETRDetectionModel or type(head) is not RTDETRDecoder or list(head.f) != [19, 22, 25]:
        raise TypeError("Expected an unmodified native RT-DETR-R18 model")
    dev = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    native = {k: v.clone() for k, v in model.state_dict().items()}

    with isolated_rng(70_000 + int(seed)):
        if cfg["rgc"]:
            _attach_rgc(model, cfg)
        if cfg["odp"]:
            _attach_odp(model, cfg)

    model.to(device=dev, dtype=dtype)
    model.__class__ = RGCODPModel
    model.rgc_odp_cfg = cfg
    model.yaml = dict(model.yaml)
    model.yaml["rgc_odp"] = dict(cfg)

    state = model.state_dict()
    gone = set(native) - set(state)
    if gone:
        raise RuntimeError(f"attach() removed native keys: {sorted(gone)[:5]}")
    if any(not torch.equal(state[k], v) for k, v in native.items()):
        raise RuntimeError("attach() altered a native parameter or buffer")
    return cfg


def gate_summary(model: nn.Module) -> dict:
    """Return mean |gamma| and |alpha| values across attached RGC / ODP branches for mechanism health logging."""
    L = getattr(model, "model", None)
    if L is None:
        return {}
    out = {}
    for idx, tag in ((S3_IDX, "gamma_s3"), (S4_IDX, "gamma_s4")):
        rgc = getattr(L[idx], "rgc", None)
        if rgc is not None and getattr(rgc, "gamma", None) is not None:
            g = rgc.gamma.detach().float()
            out[tag + "_abs_mean"] = float(g.abs().mean().item())
            out[tag + "_max"] = float(g.abs().max().item())
    if getattr(L[PROJ_S5_IDX], "s4_gamma", None) is not None:
        g8 = L[PROJ_S5_IDX].s4_gamma.detach().float()
        out["gamma_s4_aifi_abs_mean"] = float(g8.abs().mean().item())
    for idx, tag in ((Y4_REP_IDX, "alpha_y4"), (X3_REP_IDX, "alpha_x3")):
        a = getattr(L[idx], "odp_alpha", None)
        if a is not None:
            out[tag] = float(a.detach().float().item())
    return out
