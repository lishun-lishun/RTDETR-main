"""Imp3B: Local Peak Saliency-Guided Query Selection (SaliencyQuerySel).

Near-zero overhead (< 0.001M params, < 0.05ms on RTX 4090).
Computes local peak saliency (MaxPool3x3 - AvgPool3x3) on each encoder feature level
and adds a learnable residual bias to encoder classification logits before Top-K
query selection, preventing tiny UAVs from being crowded out of Top-300 queries.
"""
from typing import List
import torch
import torch.nn as nn


class LocalSaliencyBias(nn.Module):
    """Computes a lightweight single-channel local peak saliency bias per feature map."""

    def __init__(self, hidden_dim: int = 256, kernel_size: int = 3, init_alpha: float = 0.1):
        super().__init__()
        pad = kernel_size // 2
        self.max_pool = nn.MaxPool2d(kernel_size=kernel_size, stride=1, padding=pad)
        self.avg_pool = nn.AvgPool2d(kernel_size=kernel_size, stride=1, padding=pad)
        self.proj = nn.Conv2d(hidden_dim, 1, kernel_size=1, bias=True)
        # Zero-init ensures training starts identically to baseline RT-DETR
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        self.alpha = nn.Parameter(torch.tensor(float(init_alpha)))

    def forward_single(self, feat: torch.Tensor) -> torch.Tensor:
        """Args: feat of shape (B, C, H, W). Returns flattened bias (B, H*W, 1)."""
        sal = self.max_pool(feat) - self.avg_pool(feat)
        bias = self.proj(sal)  # (B, 1, H, W)
        return bias.flatten(2).transpose(1, 2)  # (B, H*W, 1)

    def forward_multiscale(self, feats: List[torch.Tensor]) -> torch.Tensor:
        """Compute concatenated saliency bias across multi-scale encoder features [S3, S4, S5].

        Args:
            feats: List of feature maps, each (B, C, H_l, W_l).

        Returns:
            Concatenated bias tensor of shape (B, sum(H_l * W_l), 1).
        """
        biases = [self.forward_single(f) for f in feats]
        return self.alpha * torch.cat(biases, dim=1)

    def forward(
        self,
        enc_outputs_class: torch.Tensor,
        feats: List[torch.Tensor],
    ) -> torch.Tensor:
        """Apply saliency bias to encoder classification logits before Top-K selection.

        Args:
            enc_outputs_class: Encoder class logits of shape (B, N_tokens, num_classes).
            feats: Multi-scale encoder feature maps matching the token order of enc_outputs_class.

        Returns:
            Biased class logits of shape (B, N_tokens, num_classes).
        """
        sal_bias = self.forward_multiscale(feats)  # (B, N_tokens, 1)
        return enc_outputs_class + sal_bias
