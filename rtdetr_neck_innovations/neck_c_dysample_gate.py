import torch
import torch.nn as nn
import torch.nn.functional as F


class DySampleLite(nn.Module):
    """Ultra-lightweight sub-pixel dynamic upsampler with static base-grid cache.
    Replaces Nearest interpolation in CCFM to reduce sub-pixel localization shift on tiny UAVs.
    """

    def __init__(self, in_channels: int, scale: int = 2, groups: int = 4):
        super().__init__()
        self.scale = int(scale)
        self.groups = int(groups)
        self.offset = nn.Conv2d(in_channels, 2 * self.groups * self.scale * self.scale, kernel_size=1)
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.offset.bias)
        self._grid_cache = {}

    def _get_grid_and_norm(self, h: int, w: int, device: torch.device, dtype: torch.dtype):
        key = (h, w, device, dtype)
        cached = self._grid_cache.get(key)
        if cached is not None:
            return cached
        s = self.scale
        gy = torch.linspace(-1 + 1 / (h * s), 1 - 1 / (h * s), h * s, device=device, dtype=dtype)
        gx = torch.linspace(-1 + 1 / (w * s), 1 - 1 / (w * s), w * s, device=device, dtype=dtype)
        grid_y, grid_x = torch.meshgrid(gy, gx, indexing="ij")
        base_grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0).contiguous()
        norm = torch.tensor([2.0 / (w * s), 2.0 / (h * s)], device=device, dtype=dtype)
        if len(self._grid_cache) > 16:
            self._grid_cache.clear()
        self._grid_cache[key] = (base_grid, norm)
        return base_grid, norm

    def convert_to_deploy(self):
        self._grid_cache.clear()
        return self

    def switch_to_deploy(self):
        return self.convert_to_deploy()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        s, g = self.scale, self.groups
        offset = torch.tanh(self.offset(x)) * 0.25
        offset = F.pixel_shuffle(offset, s)
        offset = offset.view(B * g, 2, H * s, W * s).permute(0, 2, 3, 1)

        base_grid, norm = self._get_grid_and_norm(H, W, x.device, x.dtype)
        coords = base_grid + offset * norm

        x_g = x.view(B * g, C // g, H, W)
        out = F.grid_sample(x_g, coords, mode="bilinear", padding_mode="border", align_corners=False)
        return out.view(B, C, H * s, W * s)


class SemanticGate(nn.Module):
    """High-level semantic spatial gating to suppress low-level background clutter.
    Accepts either `(low_feat, high_feat_up)` or Ultralytics YAML list `[low_feat, high_feat_up]`.
    """

    def __init__(self, high_channels: int):
        super().__init__()
        self.gate_conv = nn.Conv2d(high_channels, 1, kernel_size=1, bias=True)
        nn.init.zeros_(self.gate_conv.weight)
        nn.init.zeros_(self.gate_conv.bias)

    def convert_to_deploy(self):
        return self

    def switch_to_deploy(self):
        return self

    def forward(self, low_feat, high_feat_up=None) -> torch.Tensor:
        if high_feat_up is None and isinstance(low_feat, (list, tuple)):
            low_feat, high_feat_up = low_feat[0], low_feat[1]
        mask = torch.sigmoid(self.gate_conv(high_feat_up))
        return low_feat * (0.5 + mask)
