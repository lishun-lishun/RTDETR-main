"""AutoPath-L2 Suite (V1 + V2 + V3): Progressive Learnable Node & Path Selection Backbones for Exp32 & HRNet."""
import ultralytics.nn.tasks  # noqa: F401 - avoid circular import after install.py --apply
from .autopath_ops import (
    AutoNodeBlock,
    AutoPathExp32,
    AutoPathHRModule,
    AutoPathHRNet,
    collect_autopath_stats,
    compute_autopath_loss,
)
from .autopath_v2_ops import (
    AutoNodeBlockV2,
    AutoPathHRModuleV2,
    AutoPathV2Exp32,
    AutoPathV2HRNet,
    calibrate_deploy_latency_lut,
    collect_autopath_v2_stats,
    compute_autopath_v2_loss,
    sync_autopath_v2_to_ema,
    update_autopath_v2_schedule,
)
from .autopath_v3_ops import (
    AdaptiveTopologyController,
    AutoNodeBlockV3,
    AutoPathHRModuleV3,
    AutoPathV3Exp32,
    AutoPathV3HRNet,
    calibrate_marginal_latency_lut,
    collect_autopath_v3_stats,
    compute_autopath_v3_loss,
    freeze_v3_topology,
    sync_topology_to_ema,
)


def register_autopath_backbones() -> None:
    """Dynamically register all V1, V2, V3 AutoPath backbones into Ultralytics namespace."""
    import ultralytics.nn.tasks as tasks_mod

    tasks_mod.AutoPathExp32 = AutoPathExp32
    tasks_mod.AutoPathHRNet = AutoPathHRNet
    tasks_mod.AutoPathV2Exp32 = AutoPathV2Exp32
    tasks_mod.AutoPathV2HRNet = AutoPathV2HRNet
    tasks_mod.AutoPathV3Exp32 = AutoPathV3Exp32
    tasks_mod.AutoPathV3HRNet = AutoPathV3HRNet


__all__ = [
    "AutoNodeBlock",
    "AutoPathHRModule",
    "AutoPathExp32",
    "AutoPathHRNet",
    "AutoNodeBlockV2",
    "AutoPathHRModuleV2",
    "AutoPathV2Exp32",
    "AutoPathV2HRNet",
    "AutoNodeBlockV3",
    "AutoPathHRModuleV3",
    "AutoPathV3Exp32",
    "AutoPathV3HRNet",
    "AdaptiveTopologyController",
    "collect_autopath_stats",
    "compute_autopath_loss",
    "calibrate_deploy_latency_lut",
    "collect_autopath_v2_stats",
    "compute_autopath_v2_loss",
    "sync_autopath_v2_to_ema",
    "update_autopath_v2_schedule",
    "calibrate_marginal_latency_lut",
    "collect_autopath_v3_stats",
    "compute_autopath_v3_loss",
    "freeze_v3_topology",
    "sync_topology_to_ema",
    "register_autopath_backbones",
]
