"""AutoPath-L2: End-to-End Learnable Node & Path Selection Backbones for Exp32 & HRNet."""
import ultralytics.nn.tasks  # noqa: F401 - ensure tasks.py initializes before autopath_ops to avoid circular import
from .autopath_ops import (
    AutoNodeBlock,
    AutoPathExp32,
    AutoPathHRModule,
    AutoPathHRNet,
    collect_autopath_stats,
    compute_autopath_loss,
    register_autopath_backbones,
)

__all__ = [
    "AutoNodeBlock",
    "AutoPathHRModule",
    "AutoPathExp32",
    "AutoPathHRNet",
    "collect_autopath_stats",
    "compute_autopath_loss",
    "register_autopath_backbones",
]
