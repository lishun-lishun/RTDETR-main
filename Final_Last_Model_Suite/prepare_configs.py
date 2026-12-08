#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate and strictly smoke-test the 9 full-factorial ablation YAML configs for Final_Last_Model/DUT-Anti-UAV."""

from __future__ import annotations

import argparse
import copy
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(REPO_ROOT / ".yolo"))
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".yolo"))
if (REPO_ROOT / "ultralytics").is_dir():
    sys.path.insert(0, str(REPO_ROOT))
if (REPO_ROOT / ".pypkg").is_dir():
    sys.path.insert(0, str(REPO_ROOT / ".pypkg"))
for _fb in (
    r"E:\envs\my_env\Lib\site-packages",
    r"E:\envs\isaaclab\Lib\site-packages",
    r"E:\envs\RareCLIP\Lib\site-packages",
):
    if os.path.isdir(_fb) and _fb not in sys.path:
        sys.path.append(_fb)

import yaml

OUT_CFG_DIR = Path(__file__).resolve().parent / "configs"

SRC_PATHS = {
    "r18": REPO_ROOT / "ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml",
    "hrnet": REPO_ROOT / "RTDETR_Exp31_32_Ablation/configs/02_baseline_hrnet.yaml",
    "exp32": REPO_ROOT / "RTDETR_Exp31_32_Ablation/configs/04_imp1_exp32_hrnetrepstarfast.yaml",
    "r18_n55": REPO_ROOT / "rtdetr_neck_v17/configs/r18_neck_n55_latent_context.yaml",
    "r18_imp3": REPO_ROOT / "rtdetr_imp3_v3/configs/r18_ambiguity_cost.yaml",
    "exp32_n55": REPO_ROOT / "RTDETR_Neck_Rebuild/configs/exp32_n55.yaml",
}


def load_yaml(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required source YAML: {path}")
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def save_yaml(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def extract_imp3_diff(r18_cfg: dict, imp3_cfg: dict) -> dict:
    """Extract exact Imp3V3_AmbiguityCost diff (top-level keys + decoder head layer) from r18_ambiguity_cost.yaml."""
    extra_keys = {}
    for k, v in imp3_cfg.items():
        if k not in ("nc", "scales", "backbone", "head") and r18_cfg.get(k) != v:
            extra_keys[k] = copy.deepcopy(v)

    r18_dec = r18_cfg["head"][-1]
    imp3_dec = imp3_cfg["head"][-1]
    decoder_mod = imp3_dec[2] if imp3_dec[2] != r18_dec[2] else None
    decoder_extra_args = copy.deepcopy(imp3_dec[3][len(r18_dec[3]) :]) if len(imp3_dec[3]) > len(r18_dec[3]) else []
    decoder_args_override = copy.deepcopy(imp3_dec[3]) if imp3_dec[3] != r18_dec[3] else None

    return {
        "extra_keys": extra_keys,
        "decoder_mod": decoder_mod,
        "decoder_extra_args": decoder_extra_args,
        "decoder_args_override": decoder_args_override,
    }


def apply_imp3(base_cfg: dict, imp3_diff: dict) -> dict:
    """Apply the exact Imp3V3_AmbiguityCost configuration onto a base YAML without altering Backbone/Neck/Pairing."""
    cfg = copy.deepcopy(base_cfg)
    for k, v in imp3_diff["extra_keys"].items():
        cfg[k] = copy.deepcopy(v)

    dec = cfg["head"][-1]
    if imp3_diff["decoder_mod"] is not None:
        dec[2] = imp3_diff["decoder_mod"]
    if imp3_diff["decoder_args_override"] is not None:
        if len(imp3_diff["decoder_extra_args"]) > 0 and len(dec[3]) == len(imp3_diff["decoder_args_override"]) - len(
            imp3_diff["decoder_extra_args"]
        ):
            dec[3] = list(dec[3]) + copy.deepcopy(imp3_diff["decoder_extra_args"])
        else:
            dec[3] = copy.deepcopy(imp3_diff["decoder_args_override"])
    cfg["head"][-1] = dec
    return cfg


def build_all_configs() -> dict[str, Path]:
    r18_cfg = load_yaml(SRC_PATHS["r18"])
    hrnet_cfg = load_yaml(SRC_PATHS["hrnet"])
    exp32_cfg = load_yaml(SRC_PATHS["exp32"])
    r18_n55_cfg = load_yaml(SRC_PATHS["r18_n55"])
    r18_imp3_cfg = load_yaml(SRC_PATHS["r18_imp3"])
    exp32_n55_cfg = load_yaml(SRC_PATHS["exp32_n55"])

    imp3_diff = extract_imp3_diff(r18_cfg, r18_imp3_cfg)
    print(f"[INFO] Extracted Imp3V3_AmbiguityCost diff: {imp3_diff}", flush=True)

    configs = {
        "01_Baseline_R18": r18_cfg,
        "02_Baseline_HRNet": hrnet_cfg,
        "03_Imp1_Exp32_HRNetRepStarFast": exp32_cfg,
        "04_Imp2_R18_NeckN55": r18_n55_cfg,
        "05_Imp3_R18_AmbiguityCost": r18_imp3_cfg,
        "06_Imp1_Imp2_Exp32_NeckN55": exp32_n55_cfg,
        "07_Imp1_Imp3_Exp32_AmbiguityCost": apply_imp3(exp32_cfg, imp3_diff),
        "08_Imp2_Imp3_R18_NeckN55_AmbiguityCost": apply_imp3(r18_n55_cfg, imp3_diff),
        "09_Final_Ours_Full_Exp32_NeckN55_AmbiguityCost": apply_imp3(exp32_n55_cfg, imp3_diff),
    }

    written = {}
    for name, cfg in configs.items():
        dst = OUT_CFG_DIR / f"{name}.yaml"
        save_yaml(cfg, dst)
        written[name] = dst
        print(f"[OK] Wrote {dst}", flush=True)
    return written


def instantiate_exact_train_model(yml: Path, nc: int = 1):
    """
    Instantiate the exact model used during training, honoring:
      - `RebuildTrainer` (`build_paired`) when `nr_pair` is in YAML (`06`, `09`)
      - `PyramidTrainer` (`build_paired_pyramid`) when `paired_head` is in YAML (`04`, `08`)
      - `RTDETRDetectionModel` otherwise (`01`, `02`, `03`, `05`, `07`)
    """
    from RTDETR_Neck_Rebuild.trainer import build_paired
    from rtdetr_neck_v11.paired_init import build_paired_pyramid
    from ultralytics.nn.tasks import RTDETRDetectionModel, yaml_model_load

    raw = yaml_model_load(str(yml))
    if "nr_pair" in raw:
        return build_paired(str(yml), nc=nc, verbose=False), "RebuildTrainer(nr_pair)"
    if "paired_head" in raw:
        return build_paired_pyramid(str(yml), nc=nc, verbose=False), "PyramidTrainer(paired_head)"
    return RTDETRDetectionModel(str(yml), nc=nc, verbose=False), "RTDETRTrainer(standard)"


def smoke_test(written: dict[str, Path], device_str: str = "auto") -> None:
    import torch
    from rtdetr_imp3_v3.criterion import Imp3V3Criterion

    hr_w = REPO_ROOT / "weights" / "hrnetv2_w18-8cb57bb9.pth"
    if hr_w.is_file() and not os.environ.get("RTHRNET_PRETRAINED"):
        os.environ["RTHRNET_PRETRAINED"] = str(hr_w)

    if device_str == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)
    print(f"[SMOKE] Running 9-model forward + fuse() + init_criterion() + 1-batch backward on {device}...", flush=True)

    x_eval = torch.randn(1, 3, 640, 640, device=device)
    batch = {
        "img": torch.rand(2, 3, 256, 256, device=device),
        "batch_idx": torch.tensor([0, 0, 1], dtype=torch.long, device=device),
        "cls": torch.zeros((3, 1), dtype=torch.float32, device=device),
        "bboxes": torch.tensor(
            [[0.50, 0.50, 0.020, 0.020], [0.28, 0.34, 0.035, 0.030], [0.72, 0.64, 0.050, 0.045]],
            dtype=torch.float32,
            device=device,
        ),
    }

    imp3_targets = {
        "05_Imp3_R18_AmbiguityCost",
        "07_Imp1_Imp3_Exp32_AmbiguityCost",
        "08_Imp2_Imp3_R18_NeckN55_AmbiguityCost",
        "09_Final_Ours_Full_Exp32_NeckN55_AmbiguityCost",
    }

    fused_param_map: dict[str, int] = {}
    use_amp = device.type == "cuda"

    for name, yml in written.items():
        model, trainer_tag = instantiate_exact_train_model(yml, nc=1)
        train_params = sum(p.numel() for p in model.parameters())
        crit = model.init_criterion()
        crit_name = type(crit).__name__
        crit_mode = getattr(crit, "mode", None)

        if name in imp3_targets:
            assert isinstance(crit, Imp3V3Criterion) and crit_mode == "ambiguity_cost", (
                f"{name} failed to activate Imp3V3Criterion(mode='ambiguity_cost')! Got {crit_name}(mode={crit_mode})."
            )
        else:
            assert not isinstance(crit, Imp3V3Criterion), (
                f"{name} unexpectedly activated Imp3V3Criterion! Got {crit_name}(mode={crit_mode})."
            )

        # 1. Eval forward + fuse() + post-fuse forward
        m_eval = copy.deepcopy(model).to(device).eval()
        with torch.no_grad():
            y_pre = m_eval(x_eval)
            out_pre = y_pre[0] if isinstance(y_pre, (tuple, list)) else y_pre
            assert out_pre.shape == (1, 300, 5), f"{name}: unexpected pre-fuse shape {out_pre.shape}"
        m_eval.fuse(verbose=False)
        deploy_params = sum(p.numel() for p in m_eval.parameters())
        n_grads = sum(p.numel() for p in m_eval.parameters() if p.requires_grad)
        assert n_grads == 0, f"{name}: expected 0 grads after fuse(), got {n_grads}"
        with torch.no_grad():
            y_post = m_eval(x_eval)
            out_post = y_post[0] if isinstance(y_post, (tuple, list)) else y_post
            assert out_post.shape == (1, 300, 5), f"{name}: unexpected post-fuse shape {out_post.shape}"
        del m_eval

        # 2. 1-batch training forward + criterion + backward gradient check
        m_train = model.to(device).train()
        m_train.zero_grad(set_to_none=True)
        special_called = {"count": 0}
        if name in imp3_targets:
            m_train.criterion = m_train.init_criterion()
            orig_special = m_train.criterion._special_matches

            def _tracked_special(*a, **kw):
                special_called["count"] += 1
                return orig_special(*a, **kw)

            m_train.criterion._special_matches = _tracked_special

        with torch.amp.autocast("cuda" if use_amp else "cpu", enabled=use_amp):
            loss, items = m_train.loss(batch)
        assert torch.isfinite(loss) and torch.isfinite(items).all(), f"{name}: non-finite loss {loss}"
        if name in imp3_targets:
            assert special_called["count"] == 1, f"{name}: Imp3V3Criterion._special_matches was not called in loss()!"
        loss.backward()
        grad_tensors = [p.grad for p in m_train.parameters() if p.grad is not None]
        assert grad_tensors and all(torch.isfinite(g).all() for g in grad_tensors), f"{name}: invalid gradients!"
        del m_train

        fused_param_map[name] = deploy_params
        print(
            f"[SMOKE OK] {name:46s} | train={train_params/1e6:5.2f}M -> fused={deploy_params/1e6:5.2f}M "
            f"({deploy_params:>8d}) | trainer={trainer_tag:<27s} | criterion={crit_name}(mode={crit_mode})",
            flush=True,
        )

    # Structural zero-overhead assertions across Imp3 pairs
    assert fused_param_map["01_Baseline_R18"] == fused_param_map["05_Imp3_R18_AmbiguityCost"]
    assert fused_param_map["03_Imp1_Exp32_HRNetRepStarFast"] == fused_param_map["07_Imp1_Imp3_Exp32_AmbiguityCost"]
    assert fused_param_map["04_Imp2_R18_NeckN55"] == fused_param_map["08_Imp2_Imp3_R18_NeckN55_AmbiguityCost"]
    assert (
        fused_param_map["06_Imp1_Imp2_Exp32_NeckN55"]
        == fused_param_map["09_Final_Ours_Full_Exp32_NeckN55_AmbiguityCost"]
    )
    print("[ALL 9 MODELS PASSED FORWARD + FUSE + CRITERION + 1-BATCH BACKWARD SMOKE TESTS]", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Run forward + fuse + criterion + 1-batch backward check")
    parser.add_argument("--device", type=str, default="auto", help="Device for --smoke (`auto`, `cuda:0`, or `cpu`)")
    args = parser.parse_args()
    written = build_all_configs()
    if args.smoke:
        smoke_test(written, device_str=args.device)


if __name__ == "__main__":
    main()
