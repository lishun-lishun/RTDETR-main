"""P5 AIFI with sliding two-dimensional attention neighborhoods."""

from functools import lru_cache

import torch
from torch import nn
from torch.nn import functional as F


@lru_cache(maxsize=1)
def _natten():
    # The heads-last fused API and its capability queries are optional.
    try:
        import natten
    except (ImportError, OSError):
        return None
    required = ("na2d", "get_configs_for_cutlass_fna", "get_bwd_configs_for_cutlass_fna")
    return natten if all(hasattr(natten, name) for name in required) else None


def _axis_window(size, kernel, first, last, device):
    # Slide boundary windows inwards so every query sees min(kernel, size) keys.
    span = min(kernel, size)
    left = max(0, min(size - span, first - kernel // 2))
    right = max(0, min(size - span, last - 1 - kernel // 2)) + span
    starts = (torch.arange(first, last, device=device) - kernel // 2).clamp(0, size - span)
    offsets = torch.arange(left, right, device=device)[None, :] - starts[:, None]
    return slice(left, right), (offsets >= 0) & (offsets < span)


def _window_mask(rows, cols):
    return (rows[:, None, :, None] & cols[None, :, None, :]).flatten(2).flatten(0, 1)


def _dot_attention(query, key, value, mask):
    if hasattr(F, "scaled_dot_product_attention"):
        return F.scaled_dot_product_attention(query, key, value, attn_mask=mask)
    # Compatibility with torch 1.x. Accumulate low-precision scores in FP32.
    dtype = torch.float32 if query.dtype in (torch.float16, torch.bfloat16) else query.dtype
    scores = (query.to(dtype) * (query.shape[-1] ** -0.5)) @ key.to(dtype).transpose(-2, -1)
    return (scores.masked_fill(~mask, -torch.inf).softmax(-1) @ value.to(dtype)).to(value.dtype)


class LocalAIFI(nn.Module):
    """Native post-norm AIFI parameters, with a 7x7 sliding neighborhood at P5."""

    def __init__(self, c1, cm=2048, num_heads=8, kernel_size=7):
        super().__init__()
        from ultralytics.nn.modules.transformer import AIFI

        if not isinstance(kernel_size, int) or kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("LocalAIFI requires a positive odd kernel_size")
        # Preserve AIFI's weight names, shapes, construction order and initialization.
        native = AIFI(c1, cm, num_heads)
        for name, module in native.named_children():
            self.add_module(name, module)
        self.kernel_size = kernel_size
        self.register_buffer("_pos20", native.build_2d_sincos_position_embedding(20, 20, c1), persistent=False)
        _, axis = _axis_window(20, kernel_size, 0, 20, device="cpu")
        self.register_buffer("_mask20", _window_mask(axis, axis), persistent=False)

    def _local_attention(self, query, key, value):
        # Inputs are [B,H,W,heads,dim], the layout used by current fused NATTEN.
        batch, height, width, heads, dim = query.shape
        # NATTEN requires at least two keys per axis and a window that fits both axes.
        natten = _natten() if query.is_cuda and 1 < self.kernel_size <= min(height, width) else None
        if natten is not None and natten.get_configs_for_cutlass_fna(query, key, value):
            if not torch.is_grad_enabled() or natten.get_bwd_configs_for_cutlass_fna(query, key, value):
                return natten.na2d(query, key, value, kernel_size=self.kernel_size, backend="cutlass-fna")

        query, key, value = (tensor.permute(0, 3, 1, 2, 4) for tensor in (query, key, value))
        if height == width == 20:
            # Single SDPA launch for the standard 640px input.
            attended = _dot_attention(query.flatten(2, 3), key.flatten(2, 3), value.flatten(2, 3), self._mask20)
            return attended.transpose(1, 2).reshape(batch, height, width, heads, dim)

        # Bound each attention matrix to one query tile and its surrounding halo.
        tile = 20
        row_outputs = []
        for row in range(0, height, tile):
            row_end = min(row + tile, height)
            row_keys, row_mask = _axis_window(height, self.kernel_size, row, row_end, query.device)
            col_outputs = []
            for col in range(0, width, tile):
                col_end = min(col + tile, width)
                col_keys, col_mask = _axis_window(width, self.kernel_size, col, col_end, query.device)
                q = query[:, :, row:row_end, col:col_end].flatten(2, 3)
                k = key[:, :, row_keys, col_keys].flatten(2, 3)
                v = value[:, :, row_keys, col_keys].flatten(2, 3)
                out = _dot_attention(q, k, v, _window_mask(row_mask, col_mask))
                col_outputs.append(out.reshape(batch, heads, row_end - row, col_end - col, dim))
            row_outputs.append(torch.cat(col_outputs, dim=3))
        return torch.cat(row_outputs, dim=2).permute(0, 2, 3, 1, 4)

    def forward(self, x):
        from ultralytics.nn.modules.transformer import AIFI

        batch, channels, height, width = x.shape
        tokens = x.flatten(2).transpose(1, 2)
        pos = self._pos20 if height == width == 20 else AIFI.build_2d_sincos_position_embedding(width, height, channels)
        qk_input = tokens + pos.to(x)
        weight, bias = self.ma.in_proj_weight, self.ma.in_proj_bias
        heads = self.ma.num_heads
        shape = (batch, height, width, heads, channels // heads)
        q, k = F.linear(qk_input, weight[:2 * channels], bias[:2 * channels]).chunk(2, dim=-1)
        v = F.linear(tokens, weight[2 * channels:], bias[2 * channels:])
        out = self._local_attention(q.reshape(shape), k.reshape(shape), v.reshape(shape))
        out = self.ma.out_proj(out.reshape(batch, height * width, channels))
        tokens = self.norm1(tokens + self.dropout1(out))
        ff = self.fc2(self.dropout(self.act(self.fc1(tokens))))
        tokens = self.norm2(tokens + self.dropout2(ff))
        return tokens.transpose(1, 2).reshape(batch, channels, height, width).contiguous()
