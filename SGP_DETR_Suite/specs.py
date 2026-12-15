"""Experiment registry and factorial specification for SGP_DETR_Suite."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

SUITE_DIR = Path(__file__).resolve().parent
ROOT_DIR = SUITE_DIR.parent
CONFIG_DIR = SUITE_DIR / "configs"
DEFAULT_PROJECT = ROOT_DIR / "Final_SGP_DETR"


@dataclass(frozen=True)
class ExpSpec:
    name: str
    group: str  # "main8" or "controls"
    factors: Tuple[int, int, int]  # (B=HRPC, N=DPAD, D=BSD+UDBR)
    p5_channels: int = 512
    upsample_mode: str = "bilinear"
    readout_mode: str = "full"
    pan_decoupled: bool = True
    deconv_mode: str = "aniso2nd"
    signed_diff: bool = True
    log_box_refine: bool = True
    use_bsd_decoder: bool = False
    use_udbr_loss: bool = False
    description: str = ""

    @property
    def yaml_path(self) -> Path:
        return CONFIG_DIR / f"{self.name}.yaml"


EXPERIMENTS: Dict[str, ExpSpec] = {
    # Primary 2x2x2 Full-Factorial Matrix (8 GPUs in 1 wave)
    "M000_Baseline_R18": ExpSpec(
        name="M000_Baseline_R18", group="main8", factors=(0, 0, 0),
        p5_channels=512, use_bsd_decoder=False, use_udbr_loss=False,
        description="Native RT-DETR-R18 baseline (P3-P5, AIFI+CCFM, RTDETRDecoder)",
    ),
    "M100_HRPC": ExpSpec(
        name="M100_HRPC", group="main8", factors=(1, 0, 0),
        p5_channels=256, upsample_mode="bilinear", readout_mode="full",
        description="Innovation 1 only: HRPCBackbone(256) + native Neck/Decoder",
    ),
    "M010_DPAD": ExpSpec(
        name="M010_DPAD", group="main8", factors=(0, 1, 0),
        p5_channels=512, pan_decoupled=True, deconv_mode="aniso2nd",
        description="Innovation 2 only: Native R18 + DPADNeck + native Decoder",
    ),
    "M001_BSD_UDBR": ExpSpec(
        name="M001_BSD_UDBR", group="main8", factors=(0, 0, 1),
        p5_channels=512, use_bsd_decoder=True, use_udbr_loss=True,
        description="Innovation 3 only: Native R18/Neck + BSDDecoder + UDBRCriterion",
    ),
    "M110_HRPC_DPAD": ExpSpec(
        name="M110_HRPC_DPAD", group="main8", factors=(1, 1, 0),
        p5_channels=256, upsample_mode="bilinear", readout_mode="full",
        pan_decoupled=True, deconv_mode="aniso2nd",
        description="Innovations 1+2: HRPCBackbone + DPADNeck + native Decoder",
    ),
    "M101_HRPC_BSD_UDBR": ExpSpec(
        name="M101_HRPC_BSD_UDBR", group="main8", factors=(1, 0, 1),
        p5_channels=256, upsample_mode="bilinear", readout_mode="full",
        use_bsd_decoder=True, use_udbr_loss=True,
        description="Innovations 1+3: HRPCBackbone + native Neck + BSDDecoder + UDBRCriterion",
    ),
    "M011_DPAD_BSD_UDBR": ExpSpec(
        name="M011_DPAD_BSD_UDBR", group="main8", factors=(0, 1, 1),
        p5_channels=512, pan_decoupled=True, deconv_mode="aniso2nd",
        use_bsd_decoder=True, use_udbr_loss=True,
        description="Innovations 2+3: Native R18 + DPADNeck + BSDDecoder + UDBRCriterion",
    ),
    "M111_SGP_DETR": ExpSpec(
        name="M111_SGP_DETR", group="main8", factors=(1, 1, 1),
        p5_channels=256, upsample_mode="bilinear", readout_mode="full",
        pan_decoupled=True, deconv_mode="aniso2nd",
        use_bsd_decoder=True, use_udbr_loss=True,
        description="Full SGP-DETR (HRPCBackbone + DPADNeck + BSDDecoder + UDBRCriterion)",
    ),
    # 6 Mechanism-Verification & Falsification Controls
    "C1_HRPC_Conv3x3Readout": ExpSpec(
        name="C1_HRPC_Conv3x3Readout", group="controls", factors=(1, 0, 0),
        p5_channels=256, upsample_mode="bilinear", readout_mode="conv3x3_control",
        description="Control C1: Replace 4x4 zero-phase polyphase-clamp readout with 3x3 s=2 conv",
    ),
    "C2_HRPC_NearestUp": ExpSpec(
        name="C2_HRPC_NearestUp", group="controls", factors=(1, 0, 0),
        p5_channels=256, upsample_mode="nearest", readout_mode="haar2x2_only",
        description="Control C2: Replace bilinear retro-gate & surround clamp with nearest + 2x2 haar only",
    ),
    "C3_DPAD_PANCoupled": ExpSpec(
        name="C3_DPAD_PANCoupled", group="controls", factors=(0, 1, 0),
        p5_channels=512, pan_decoupled=False, deconv_mode="aniso2nd",
        description="Control C3: Couple PAN down34 to full F3 [geo||ctx] instead of f3_ctx only",
    ),
    "C4_DPAD_IsoCDC": ExpSpec(
        name="C4_DPAD_IsoCDC", group="controls", factors=(0, 1, 0),
        p5_channels=512, pan_decoupled=True, deconv_mode="iso_cdc",
        description="Control C4: Replace 2nd-order anisotropic (Dxx,Dyy) with 1st-order isotropic CDC",
    ),
    "C5_BSD_DecoderOnly": ExpSpec(
        name="C5_BSD_DecoderOnly", group="controls", factors=(0, 0, 1),
        p5_channels=512, use_bsd_decoder=True, use_udbr_loss=False,
        description="Control C5: Isolate Innovation 3A (BSDDecoder) without UDBRCriterion",
    ),
    "C6_UDBR_LossOnly": ExpSpec(
        name="C6_UDBR_LossOnly", group="controls", factors=(0, 0, 1),
        p5_channels=512, use_bsd_decoder=False, use_udbr_loss=True,
        description="Control C6: Isolate Innovation 3B (UDBRCriterion) on native R18 architecture",
    ),
}

MAIN8_ORDER: Tuple[str, ...] = tuple(k for k, v in EXPERIMENTS.items() if v.group == "main8")
CONTROLS_ORDER: Tuple[str, ...] = tuple(k for k, v in EXPERIMENTS.items() if v.group == "controls")
ALL_ORDER: Tuple[str, ...] = MAIN8_ORDER + CONTROLS_ORDER
R18_KEY = "M000_Baseline_R18"


def select(only: str = "main8") -> List[str]:
    key = (only or "main8").strip()
    if key == "main8":
        return list(MAIN8_ORDER)
    if key == "controls":
        return list(CONTROLS_ORDER)
    if key == "all":
        return list(ALL_ORDER)
    names = [part.strip() for part in key.split(",") if part.strip()]
    unknown = [n for n in names if n not in EXPERIMENTS]
    if unknown:
        raise ValueError(f"Unknown experiment names: {unknown}. Valid: {list(EXPERIMENTS)}")
    return list(dict.fromkeys(names))


def model_file(name: str) -> Path:
    if name not in EXPERIMENTS:
        raise KeyError(f"Unknown experiment: {name!r}")
    return EXPERIMENTS[name].yaml_path
