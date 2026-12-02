"""Match the DirectP5 decoder initialization to the corresponding native CCFM run."""

from copy import deepcopy
from pathlib import Path

import torch
import yaml

from ultralytics.models.rtdetr.train import RTDETRTrainer
from ultralytics.nn.tasks import RTDETRDetectionModel, yaml_model_load
from ultralytics.utils import RANK


def build_direct_p5(cfg, nc, verbose=False):
    # Removing the last PAN block shifts the random draws for the decoder.
    # Build the shorter CPU model in a fork, then construct the native reference
    # from the original RNG state, as the ordinary trainer would.
    cfg = deepcopy(cfg) if isinstance(cfg, dict) else yaml_model_load(cfg)
    root = Path(__file__).resolve().parents[1]
    if cfg["backbone"][0][2] == "HRNetStarFast":
        reference = root / "RTDETR_Final_Paper_Suite/configs/final_imp1_backbone_hrnetstarfast.yaml"
    else:
        reference = root / "ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml"
    native_cfg = deepcopy(cfg)
    native_cfg["head"] = yaml.safe_load(reference.read_text(encoding="utf-8"))["head"]
    if native_cfg["head"][:-4] != cfg["head"][:-1] or native_cfg["head"][-1][1:] != cfg["head"][-1][1:]:
        raise ValueError("DirectP5 expects the native CCFM through P4 and the original RTDETRDecoder")
    with torch.random.fork_rng(devices=[]):
        model = RTDETRDetectionModel(cfg, nc=nc, verbose=verbose)
    native = RTDETRDetectionModel(native_cfg, nc=nc, verbose=False)
    model.model[-1].load_state_dict(native.model[-1].state_dict(), strict=True)
    return model


class DirectP5Trainer(RTDETRTrainer):
    """Use a paired random initialization for new runs and honor supplied checkpoints."""

    def get_model(self, cfg=None, weights=None, verbose=True):
        if weights is not None:
            return super().get_model(cfg, weights, verbose)
        return build_direct_p5(cfg, self.data["nc"], verbose=verbose and RANK == -1)
