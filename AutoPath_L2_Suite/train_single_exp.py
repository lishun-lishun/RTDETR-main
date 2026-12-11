#!/usr/bin/env python3
"""Single-experiment trainer for AutoPath-L2 V1 (01, 02), V2 (03, 04), and V3 (05, 06)
under the 100% locked exp31_legacy recipe.
"""
import argparse
import copy
import json
import os
import sys
from pathlib import Path

SUITE_DIR = Path(__file__).resolve().parent
REPO_ROOT = SUITE_DIR.parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(REPO_ROOT / ".yolo"))
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".yolo"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)

import torch
from ultralytics.models.rtdetr.train import RTDETRTrainer
from ultralytics.nn.tasks import RTDETRDetectionModel
from ultralytics.utils import LOGGER

from AutoPath_L2_Suite import (
    AdaptiveTopologyController,
    AutoNodeBlockV2,
    AutoNodeBlockV3,
    AutoPathHRModuleV2,
    AutoPathHRModuleV3,
    calibrate_deploy_latency_lut,
    calibrate_marginal_latency_lut,
    collect_autopath_stats,
    collect_autopath_v2_stats,
    collect_autopath_v3_stats,
    compute_autopath_loss,
    compute_autopath_v2_loss,
    compute_autopath_v3_loss,
    register_autopath_backbones,
    sync_autopath_v2_to_ema,
    sync_topology_to_ema,
    update_autopath_v2_schedule,
)

VALID_EXPS = (
    "01_AutoPathL2_Exp32",
    "02_AutoPathL2_HRNet",
    "03_AutoPathL2V2_Exp32",
    "04_AutoPathL2V2_HRNet",
    "05_AutoPathL2V3_Exp32",
    "06_AutoPathL2V3_HRNet",
)

LEGACY_RECIPE = dict(
    epochs=150,
    patience=0,
    batch=8,
    imgsz=640,
    optimizer="AdamW",
    lr0=0.0001,
    lrf=0.1,
    momentum=0.9,
    weight_decay=0.0001,
    warmup_epochs=5.0,
    cos_lr=True,
    amp=True,
    mosaic=0.0,
    close_mosaic=0,
    mixup=0.0,
    copy_paste=0.0,
    deterministic=False,
    seed=0,
    workers=8,
    plots=True,
    pretrained=False,
)


def resolve_effective_device(device_arg: str) -> str:
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if cvd:
        vis = [x.strip() for x in cvd.split(",") if x.strip()]
        if len(vis) == 1:
            return ""
    return str(device_arg)


def pin_hrnet_pretrained() -> None:
    if os.environ.get("RTHRNET_PRETRAINED"):
        return
    for cand in (
        REPO_ROOT / "weights" / "hrnetv2_w18-8cb57bb9.pth",
        Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "hrnetv2_w18-8cb57bb9.pth",
    ):
        if cand.is_file():
            os.environ["RTHRNET_PRETRAINED"] = str(cand)
            break


def _detect_version(model: torch.nn.Module) -> str:
    for m in model.modules():
        if getattr(m, "autopath_v3", False):
            return "v3"
        if getattr(m, "autopath_v2", False):
            return "v2"
    return "v1"


class AutoPathDetectionModel(RTDETRDetectionModel):
    """RTDETRDetectionModel dispatching V1, V2, or V3 AutoPath self-learning loss."""

    def loss(self, batch, preds=None):
        loss, items = super().loss(batch, preds)
        if self.training:
            ep = int(getattr(self, "_autopath_epoch", 0))
            ver = _detect_version(self.model)
            if ver == "v3":
                aux = compute_autopath_v3_loss(self.model, batch=batch, epoch=ep, warmup_epochs=10, ramp_end=30)
            elif ver == "v2":
                aux = compute_autopath_v2_loss(self.model, epoch=ep, warmup_epochs=10, ramp_end=30, freeze_epoch=95)
            else:
                aux = compute_autopath_loss(self.model, epoch=ep, warmup_start=5, warmup_end=25)
            if aux is not None:
                loss = loss + aux
        return loss, items


class SafeAutoPathTrainer(RTDETRTrainer):
    """Unified trainer for V1 (unchanged), V2 (LUT + 3-phase freeze), and V3 (Marginal LUT + Adaptive Freeze + EMA Sync + best_frozen.pt)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._v3_ctrl = AdaptiveTopologyController(warmup_epochs=10, min_search_epoch=45, max_search_epoch=105)
        self._best_frozen_fitness = -1.0

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = AutoPathDetectionModel(cfg, nc=self.data["nc"], verbose=verbose)
        if weights:
            model.load(weights)
        return model

    def build_optimizer(self, model, name="auto", lr=0.001, momentum=0.9, decay=1e-5, iterations=1e5):
        opt = super().build_optimizer(model, name=name, lr=lr, momentum=momentum, decay=decay, iterations=iterations)
        ver = _detect_version(model)
        if ver == "v1":
            return opt

        gate_params, gate_ids = [], set()
        for m in model.modules():
            if isinstance(m, (AutoNodeBlockV2, AutoNodeBlockV3)) and m.logit is not None:
                gate_params.append(m.logit)
                gate_ids.add(id(m.logit))
            elif isinstance(m, (AutoPathHRModuleV2, AutoPathHRModuleV3)) and m.edge_logits is not None:
                gate_params.append(m.edge_logits)
                gate_ids.add(id(m.edge_logits))

        if gate_params:
            for g in opt.param_groups:
                g["params"] = [p for p in g["params"] if id(p) not in gate_ids]
            gate_lr = float(lr) * 10.0
            opt.add_param_group({"params": gate_params, "lr": gate_lr, "initial_lr": gate_lr, "weight_decay": 0.0})
            LOGGER.info(f"[AutoPath-{ver.upper()}] Dedicated Gate Optimizer Group: {len(gate_params)} tensors @ lr={gate_lr:.6f}, wd=0.0")
        return opt

    def _setup_train(self, world_size):
        super()._setup_train(world_size)
        self.add_callback("on_train_start", self._on_autopath_train_start)
        self.add_callback("on_train_epoch_start", self._on_autopath_epoch_start)
        self.add_callback("on_fit_epoch_end", self._on_autopath_fit_epoch_end)

    def _get_raw_and_ema(self, trainer):
        raw_m = trainer.model.module if hasattr(trainer.model, "module") else trainer.model
        ema_m = trainer.ema.ema if getattr(trainer, "ema", None) is not None else None
        return raw_m, ema_m

    def _on_autopath_train_start(self, trainer):
        raw_m, ema_m = self._get_raw_and_ema(trainer)
        ver = _detect_version(raw_m)
        dev = next(raw_m.parameters()).device
        if ver == "v3":
            lut = calibrate_marginal_latency_lut(raw_m, device=dev, batch=int(trainer.args.batch), imgsz=int(trainer.args.imgsz))
            lut_path = Path(trainer.save_dir) / "marginal_latency_lut.json"
            lut_path.write_text(json.dumps(lut, indent=2), encoding="utf-8")
            sync_topology_to_ema(raw_m, ema_m)
            LOGGER.info(f"[AutoPath-V3] Calibrated End-to-End Marginal GPU Latency LUT ({len(lut)} entries) -> {lut_path}")
        elif ver == "v2":
            lut = calibrate_deploy_latency_lut(raw_m, device=dev, batch=int(trainer.args.batch))
            sync_autopath_v2_to_ema(raw_m, ema_m)
            lut_path = Path(trainer.save_dir) / "latency_lut.json"
            lut_path.write_text(json.dumps(lut, indent=2), encoding="utf-8")
            LOGGER.info(f"[AutoPath-V2] Calibrated deploy-state GPU latency LUT ({len(lut)} entries) -> {lut_path}")

    def _on_autopath_epoch_start(self, trainer):
        raw_m, ema_m = self._get_raw_and_ema(trainer)
        raw_m._autopath_epoch = int(trainer.epoch)
        ver = _detect_version(raw_m)
        if ver == "v3":
            sched = self._v3_ctrl.step_epoch_start(raw_m, epoch=int(trainer.epoch), ema_model=ema_m)
            if trainer.epoch in (0, 10) or sched["frozen"]:
                LOGGER.info(f"[AutoPath-V3 Ep {trainer.epoch + 1}] Phase={sched['phase']} (tau={sched['tau']}, frozen={sched['frozen']})")
        elif ver == "v2":
            sched = update_autopath_v2_schedule(raw_m, epoch=int(trainer.epoch), warmup_epochs=10, freeze_epoch=95)
            sync_autopath_v2_to_ema(raw_m, ema_m)
            if trainer.epoch in (0, 10, 95):
                LOGGER.info(f"[AutoPath-V2 Ep {trainer.epoch + 1}] Phase={sched['phase']} (tau={sched['tau']}, frozen={sched['frozen']})")

    def _on_autopath_fit_epoch_end(self, trainer):
        raw_m, ema_m = self._get_raw_and_ema(trainer)
        ver = _detect_version(raw_m)
        metrics = getattr(trainer, "metrics", {}) or {}
        val_map = float(metrics.get("metrics/mAP50-95(B)", metrics.get("metrics/mAP50-95", 0.0)))
        val_map50 = float(metrics.get("metrics/mAP50(B)", metrics.get("metrics/mAP50", 0.0)))
        fitness = 0.1 * val_map50 + 0.9 * val_map

        if ver == "v3":
            stats = self._v3_ctrl.step_epoch_end(raw_m, epoch=int(trainer.epoch), val_map50_95=val_map, ema_model=ema_m)
            LOGGER.info(
                f"[AutoPath-V3 Ep {trainer.epoch + 1}/{trainer.epochs}] "
                f"Nodes: {stats['nodes_active']}/{stats['nodes_total']} | "
                f"Paths: {stats['edges_active']}/{stats['edges_total']} | "
                f"LatRatio: {stats['active_latency_ratio']*100:.1f}% | "
                f"Flip: {stats['flip_rate']*100:.1f}% | Frozen: {stats['frozen']} {stats['freeze_reason']}"
            )
            # Save best_frozen.pt strictly after topology freeze with Train/EMA topology synced
            if stats["frozen"] and fitness > self._best_frozen_fitness:
                self._best_frozen_fitness = fitness
                sync_topology_to_ema(raw_m, ema_m)
                best_frozen_pt = Path(trainer.save_dir) / "weights" / "best_frozen.pt"
                best_frozen_pt.parent.mkdir(parents=True, exist_ok=True)
                save_m = copy.deepcopy(ema_m if ema_m is not None else raw_m).cpu().half()
                torch.save({"epoch": trainer.epoch, "best_fitness": fitness, "model": save_m, "ema": None}, best_frozen_pt)
                LOGGER.info(f"[AutoPath-V3] Saved best_frozen.pt (Ep {trainer.epoch + 1}, fitness={fitness:.4f}, val_mAP50:95={val_map:.4f})")
        elif ver == "v2":
            stats = collect_autopath_v2_stats(raw_m)
            LOGGER.info(
                f"[AutoPath-V2 Ep {trainer.epoch + 1}/{trainer.epochs}] "
                f"Nodes: {stats['nodes_active']}/{stats['nodes_total']} | "
                f"Paths: {stats['edges_active']}/{stats['edges_total']} | "
                f"ActiveLatencyRatio: {stats['active_latency_ratio']*100:.1f}%"
            )
        else:
            stats = collect_autopath_stats(raw_m)
            LOGGER.info(
                f"[AutoPath-V1 Ep {trainer.epoch + 1}/{trainer.epochs}] "
                f"Nodes: {stats['nodes_active']}/{stats['nodes_total']} | "
                f"Paths: {stats['edges_active']}/{stats['edges_total']} | "
                f"ActiveCostRatio: {stats['active_cost_ratio']*100:.1f}%"
            )

        topo_path = Path(trainer.save_dir) / "autopath_topology.json"
        topo_path.write_text(json.dumps({"epoch": trainer.epoch + 1, **stats}, indent=2), encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exp", type=str, required=True, choices=list(VALID_EXPS))
    p.add_argument("--data", type=str, default="dataset/DUT-Anti-UAV.yaml")
    p.add_argument("--project", type=str, default="Final_AutoPath_L2/DUT-Anti-UAV")
    p.add_argument("--device", type=str, default="0")
    p.add_argument("--epochs", type=int, default=150)
    args = p.parse_args()

    register_autopath_backbones()
    pin_hrnet_pretrained()

    cfg_path = SUITE_DIR / "configs" / f"{args.exp}.yaml"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config {cfg_path}. Run prepare_configs.py first.")

    data_path = Path(args.data)
    if not data_path.is_absolute():
        data_path = (REPO_ROOT / data_path).resolve()
    save_dir = (REPO_ROOT / args.project / args.exp).resolve()
    save_dir.mkdir(parents=True, exist_ok=True)
    try:
        from RTDETR_Exp31_32_Ablation.train_8exp import resolve_abs_dataset_yaml

        ds_name = data_path.stem if data_path.suffix in (".yaml", ".yml") else "DUT-Anti-UAV"
        custom_str = str(data_path) if data_path.is_file() else ""
        data_path = resolve_abs_dataset_yaml(ds_name, custom_data=custom_str, out_root=save_dir)
    except Exception:
        if not data_path.is_file():
            raise FileNotFoundError(f"Dataset YAML not found: {data_path}")
    last_pt = save_dir / "weights" / "last.pt"
    resume = last_pt.is_file()

    overrides = dict(LEGACY_RECIPE)
    overrides.update(
        model=str(last_pt if resume else cfg_path),
        data=str(data_path),
        project=str((REPO_ROOT / args.project).resolve()),
        name=args.exp,
        exist_ok=True,
        resume=resume,
        device=resolve_effective_device(args.device),
        epochs=int(args.epochs),
    )

    print(f"[TRAIN] {args.exp} | resume={resume} | device={overrides['device']!r} | save_dir={save_dir}")
    trainer = SafeAutoPathTrainer(overrides=overrides)
    trainer.train()


if __name__ == "__main__":
    main()
