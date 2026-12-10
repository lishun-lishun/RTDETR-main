# -*- coding: utf-8 -*-
"""Non-Invasive On-Demand Cross-Stage Feature Fetching Backbone Suite (`Exp32_OnDemand_Backbone`)."""

from .ondemand_backbone import HRNetOnDemandExp32, VALID_OD_VARIANTS, register_ondemand_backbone
from .ondemand_ops import OnDemandDualFetcher, OnDemandLatentBus, SparseGateHRModule, SubBranchHRModule

register_ondemand_backbone()

__all__ = [
    "HRNetOnDemandExp32",
    "VALID_OD_VARIANTS",
    "register_ondemand_backbone",
    "OnDemandLatentBus",
    "OnDemandDualFetcher",
    "SparseGateHRModule",
    "SubBranchHRModule",
]
