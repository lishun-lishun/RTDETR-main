"""Use the native model's random draws for shared layers in rewired pyramids."""

from copy import deepcopy
from pathlib import Path

import torch
import yaml

from ultralytics.models.rtdetr.train import RTDETRTrainer
from ultralytics.nn.tasks import RTDETRDetectionModel, yaml_model_load
from ultralytics.utils import RANK


def build_paired_pyramid(cfg, nc, verbose=False):
    cfg = deepcopy(cfg) if isinstance(cfg, dict) else yaml_model_load(cfg)
    root = Path(__file__).resolve().parents[1]
    if cfg["backbone"][0][2] == "HRNetStarFast":
        parent = root / "RTDETR_Final_Paper_Suite/configs/final_imp1_backbone_hrnetstarfast.yaml"
    elif cfg["backbone"][0][2] == "BaseHRNetV2W18":
        parent = root / "ultralytics/cfg/models/rt-detr/exp1_base_hrnet_w18.yaml"
    else:
        parent = root / "ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml"
    native_cfg = deepcopy(cfg)
    mapping = native_cfg.pop("paired_head")
    native_cfg["head"] = yaml.safe_load(parent.read_text(encoding="utf-8"))["head"]
    if mapping.get(len(cfg["head"]) - 1) != len(native_cfg["head"]) - 1:
        raise ValueError("paired_head must include the native decoder")
    with torch.random.fork_rng(devices=[]):
        model = RTDETRDetectionModel(cfg, nc=nc, verbose=verbose)
    native = RTDETRDetectionModel(native_cfg, nc=nc, verbose=False)
    start = len(cfg["backbone"])
    for target, source in mapping.items():
        layer = model.model[start + target]
        reference = native.model[start + source]
        if type(layer) is not type(reference):
            raise ValueError(f"Incompatible head layers in paired_head: {target} -> {source}")
        layer.load_state_dict(reference.state_dict(), strict=True)
    return model


class PyramidTrainer(RTDETRTrainer):
    def get_model(self, cfg=None, weights=None, verbose=True):
        if weights is not None:
            return super().get_model(cfg, weights, verbose)
        return build_paired_pyramid(cfg, self.data["nc"], verbose=verbose and RANK == -1)
