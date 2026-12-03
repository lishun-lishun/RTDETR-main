"""RT-DETR Neck v9 candidates (NeckN9 - NeckN12): P3 bi-directional decoupling and dual-band CDC reparameterization."""

from .dual_cdc import DualBandCDCRepC3, DualBandCDCRepConv

__all__ = ["DualBandCDCRepConv", "DualBandCDCRepC3"]
