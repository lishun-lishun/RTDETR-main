# -*- coding: utf-8 -*-
"""Bridge exporting `rtdetr_neck_innovations` modules into `ultralytics.nn.modules`."""

from rtdetr_neck_innovations import (
    ConvNormAct,
    fuse_conv_bn,
    LocalContrastEnhance,
    RepPConvBlock,
    LCDRepPConvC3,
    AsymRepConv,
    StarRepC3,
    DySampleLite,
    SemanticGate,
    DynamicTanh,
    DyTStripAIFI,
    MaxConvDown,
    RepEdgeBlock,
    RepEdgeC3,
    RepEdgeAntiAliasDown,
    RepAntiAliasDown,
    SemGateFuse,
)

__all__ = [
    "ConvNormAct",
    "fuse_conv_bn",
    "LocalContrastEnhance",
    "RepPConvBlock",
    "LCDRepPConvC3",
    "AsymRepConv",
    "StarRepC3",
    "DySampleLite",
    "SemanticGate",
    "DynamicTanh",
    "DyTStripAIFI",
    "MaxConvDown",
    "RepEdgeBlock",
    "RepEdgeC3",
    "RepEdgeAntiAliasDown",
    "RepAntiAliasDown",  # Legacy direct import only; modules.__init__ exports the historical Neck V2 class.
    "SemGateFuse",
]
