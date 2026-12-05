"""Paired initialization, PRCF auxiliary loss, and diagnostic logging (opt-in only)."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List

import torch

from ultralytics.models.rtdetr.train import RTDETRTrainer
from ultralytics.nn.tasks import RTDETRDetectionModel, yaml_model_load
from ultralytics.utils import LOGGER, RANK

from .generate_configs import PARENTS
from .modules import ConflictAwarePAN, PredictiveResidualFusion

ROOT = Path(__file__).resolve().parents[1]


class RebuildDetectionModel(RTDETRDetectionModel):
    def loss(self, batch, preds=None):
        prcf_mods: List[PredictiveResidualFusion] = [m for m in self.modules() if isinstance(m, PredictiveResidualFusion)]
        for m in prcf_mods:
            m.pred_aux = None
            m.last_stats = None
            m.capture_aux = self.training and preds is None
        try:
            loss, items = super().loss(batch, preds)
            aux_stats: Dict[str, float] = {}
            for idx, m in enumerate(prcf_mods):
                if m.pred_aux is not None:
                    loss = loss + m.pred_aux
                if m.last_stats is not None:
                    aux_stats.update({f"n53_{idx}_{k}": v for k, v in m.last_stats.items()})
            self._n53_last_stats = aux_stats or None
            return loss, items
        finally:
            for m in prcf_mods:
                m.capture_aux = False
                m.pred_aux = None


def build_paired(cfg, nc: int, verbose: bool = False, aux_weight: float | None = None, diag_n52: bool = False):
    cfg = deepcopy(cfg) if isinstance(cfg, dict) else yaml_model_load(cfg)
    parent = ROOT / PARENTS[cfg["nr_parent"]]
    with torch.random.fork_rng(devices=[]):
        model = RebuildDetectionModel(deepcopy(cfg), nc=nc, verbose=verbose)
    ref = RTDETRDetectionModel(str(parent), nc=nc, verbose=False)
    for dest, src in cfg["nr_pair"].items():
        a = model.model[int(dest)]
        b = ref.model[int(src)]
        if type(a) is not type(b):
            raise RuntimeError(f"Pair type mismatch {dest}->{src}: {type(a)} vs {type(b)}")
        a.load_state_dict(b.state_dict(), strict=True)
    for m in model.modules():
        if isinstance(m, PredictiveResidualFusion) and aux_weight is not None:
            m.aux_weight = float(aux_weight)
        if isinstance(m, ConflictAwarePAN) and diag_n52:
            m.set_diag(True)
    return model


class RebuildTrainer(RTDETRTrainer):
    _nr_aux_weight: float | None = None
    _nr_diag_n52: bool = False

    def check_resume(self, overrides):
        super().check_resume(overrides)
        if getattr(self, "resume", False):
            # Preserve exact run directory even when initial training saved exist_ok=False.
            self.args.exist_ok = True
            if isinstance(overrides, dict) and overrides.get("resume"):
                res_path = Path(str(overrides["resume"]))
                if res_path.is_file() and res_path.parent.name == "weights":
                    self.args.save_dir = str(res_path.parents[1])

    def get_model(self, cfg=None, weights=None, verbose: bool = True):
        if weights is not None:
            # Keep RebuildDetectionModel on resume/pretrained reload so N53 retains auxiliary supervision.
            model = RebuildDetectionModel(cfg, nc=self.data["nc"], verbose=verbose and RANK == -1)
            model.load(weights)
            for m in model.modules():
                if isinstance(m, PredictiveResidualFusion) and self._nr_aux_weight is not None:
                    m.aux_weight = float(self._nr_aux_weight)
                if isinstance(m, ConflictAwarePAN) and self._nr_diag_n52:
                    m.set_diag(True)
            return model
        return build_paired(
            cfg,
            self.data["nc"],
            verbose=verbose and RANK == -1,
            aux_weight=self._nr_aux_weight,
            diag_n52=self._nr_diag_n52,
        )

    def _do_train(self, world_size: int = 1):
        self.add_callback("on_train_epoch_end", _log_rebuild_diagnostics)
        super()._do_train(world_size)


def _log_rebuild_diagnostics(trainer: Any) -> None:
    if RANK not in (-1, 0):
        return
    model = trainer.model.module if hasattr(trainer.model, "module") else trainer.model
    n52_logs = [m.pop_diag_summary() for m in model.modules() if isinstance(m, ConflictAwarePAN)]
    n52_logs = [d for d in n52_logs if d is not None]
    n53_stats = getattr(model, "_n53_last_stats", None)
    if n52_logs:
        for i, d in enumerate(n52_logs):
            LOGGER.info(
                f"[N52 Diag epoch {trainer.epoch + 1}] branch={i} "
                f"conflict_rate={d['conflict_rate']:.3f} cos_before={d['cos_mean']:.4f} "
                f"cos_after={d['cos_after_mean']:.4f} gd_norm={d['gd_norm']:.3e} gp_norm={d['gp_norm']:.3e}"
            )
    if n53_stats:
        LOGGER.info(f"[N53 Diag epoch {trainer.epoch + 1}] {n53_stats}")
