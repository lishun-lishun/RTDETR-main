"""R18_IDRealloc_Suite: Information-Density-Driven Scale-Bandwidth Reallocation ResNet-18."""
import ultralytics.nn.tasks  # noqa: F401 - avoid circular import after install.py --apply
from .id_realloc_r18 import (
    FuseableDWConvBN,
    IDReallocResNet18,
    IsoCSLCBlock,
    PolyPhaseBasicBlock,
    StaticContextExit,
    register_id_realloc_r18,
)

__all__ = [
    "FuseableDWConvBN",
    "IDReallocResNet18",
    "IsoCSLCBlock",
    "PolyPhaseBasicBlock",
    "StaticContextExit",
    "register_id_realloc_r18",
]
