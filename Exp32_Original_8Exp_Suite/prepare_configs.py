#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate and strictly smoke-test the 8 original-Exp32 ablation YAML configs on DUT-Anti-UAV:
  01_Baseline_R18             : RT-DETR-R18 (official baseline, Native Neck + Native GIoU)
  02_Baseline_HRNet           : HRNetV2-W18 + Native Neck + Native GIoU
  03_Imp1_Exp32_Backbone      : HRNetRepStarFast + Native Neck + Native GIoU
  04_Imp2_HRNet_HiLoHaar      : HRNetV2-W18 + HiLoLinearAIFI & Haar PAN + Native GIoU
  05_Imp3_HRNet_InnerNWD      : HRNetV2-W18 + Native Neck + Inner-GIoU + NWD
  06_Imp1_Imp2_Exp32_HiLoHaar : HRNetRepStarFast + HiLoLinearAIFI & Haar PAN + Native GIoU
  07_Imp1_Imp3_Exp32_InnerNWD : HRNetRepStarFast + Native Neck + Inner-GIoU + NWD
  08_Full_Exp32_All           : HRNetRepStarFast + HiLoLinearAIFI & Haar PAN + Inner-GIoU + NWD
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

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

SUITE_DIR = Path(__file__).resolve().parent
if str(SUITE_DIR) not in sys.path:
    sys.path.insert(0, str(SUITE_DIR))

OUT_CFG_DIR = SUITE_DIR / "configs"
MANIFEST_PATH = SUITE_DIR / "manifest.json"


def load_yaml(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required YAML: {path}")
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def save_yaml(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")


def locate_source_yamls(override_exp32_full: str | None = None) -> dict[str, Path]:
    r18 = REPO_ROOT / "ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml"
    hrnet = REPO_ROOT / "RTDETR_Exp31_32_Ablation/configs/02_baseline_hrnet.yaml"
    exp32_backbone = REPO_ROOT / "RTDETR_Exp31_32_Ablation/configs/04_imp1_exp32_hrnetrepstarfast.yaml"

    if override_exp32_full:
        exp32_full = Path(override_exp32_full)
        if not exp32_full.is_absolute():
            exp32_full = REPO_ROOT / exp32_full
    else:
        exp32_full = REPO_ROOT / "RTDETR_Exp31_32_Ablation/configs/08_exp32_full.yaml"

    for key, p in (
        ("r18", r18),
        ("hrnet", hrnet),
        ("exp32_backbone", exp32_backbone),
        ("exp32_full", exp32_full),
    ):
        if not p.is_file():
            raise FileNotFoundError(f"Missing canonical source YAML `{key}`: {p}")

    return {
        "r18": r18,
        "hrnet": hrnet,
        "exp32_backbone": exp32_backbone,
        "exp32_full": exp32_full,
    }


def graft_head(backbone_cfg: dict, head_donor_cfg: dict) -> dict:
    """Combine 4-entry HRNet backbone (`0..3`) with `HiLoLinearAIFI + HaarDownsample PAN` head (`4..22`)."""
    if len(backbone_cfg["backbone"]) != len(head_donor_cfg["backbone"]):
        raise ValueError(
            f"Backbone layer count mismatch ({len(backbone_cfg['backbone'])} vs {len(head_donor_cfg['backbone'])})."
        )
    out = copy.deepcopy(backbone_cfg)
    out["head"] = copy.deepcopy(head_donor_cfg["head"])
    return out


def build_all_configs(override_exp32_full: str | None = None) -> dict:
    srcs = locate_source_yamls(override_exp32_full)
    print("[INFO] Resolved canonical source YAMLs:", flush=True)
    for k, v in srcs.items():
        print(f"  - {k:15s}: {v}", flush=True)

    r18_cfg = load_yaml(srcs["r18"])
    hrnet_cfg = load_yaml(srcs["hrnet"])
    exp32_bb_cfg = load_yaml(srcs["exp32_backbone"])
    exp32_full_cfg = load_yaml(srcs["exp32_full"])

    hrnet_hilohaar_cfg = graft_head(hrnet_cfg, exp32_full_cfg)
    exp32_hilohaar_cfg = graft_head(exp32_bb_cfg, exp32_full_cfg)

    exp_specs = [
        ("01_Baseline_R18", r18_cfg, False),
        ("02_Baseline_HRNet", hrnet_cfg, False),
        ("03_Imp1_Exp32_Backbone", exp32_bb_cfg, False),
        ("04_Imp2_HRNet_HiLoHaar", hrnet_hilohaar_cfg, False),
        ("05_Imp3_HRNet_InnerNWD", copy.deepcopy(hrnet_cfg), True),
        ("06_Imp1_Imp2_Exp32_HiLoHaar", exp32_hilohaar_cfg, False),
        ("07_Imp1_Imp3_Exp32_InnerNWD", copy.deepcopy(exp32_bb_cfg), True),
        ("08_Full_Exp32_All", copy.deepcopy(exp32_hilohaar_cfg), True),
    ]

    manifest = {
        "source_yamls": {k: str(v.relative_to(REPO_ROOT).as_posix()) for k, v in srcs.items()},
        "experiments": [],
    }

    for name, cfg, use_inner_nwd in exp_specs:
        dst = OUT_CFG_DIR / f"{name}.yaml"
        save_yaml(cfg, dst)
        manifest["experiments"].append(
            {
                "name": name,
                "yaml": str(dst.relative_to(REPO_ROOT).as_posix()),
                "use_inner_nwd": bool(use_inner_nwd),
            }
        )
        print(f"[OK] Wrote {dst} (use_inner_nwd={use_inner_nwd})", flush=True)

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Wrote manifest -> {MANIFEST_PATH}", flush=True)
    return manifest


def compute_exact_gflops(model, imgsz: int = 640) -> float:
    import torch
    from ultralytics.utils.torch_utils import get_flops

    try:
        from torch.utils.flop_counter import FlopCounterMode

        m_cpu = copy.deepcopy(model).cpu().float().eval()
        x = torch.zeros((1, 3, imgsz, imgsz), dtype=torch.float32)
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            _ = m_cpu(x)
        gf = float(fc.get_total_flops()) / 1e9
        if gf > 0.0:
            return gf
    except Exception:
        pass
    return float(get_flops(copy.deepcopy(model).cpu().float().eval(), imgsz=imgsz))


def smoke_test(manifest: dict, device_str: str = "auto") -> None:
    import torch
    import ultralytics.nn.modules.exp28_plus as exp28_mod
    from ultralytics.nn.tasks import RTDETRDetectionModel

    from train_single_exp import apply_inner_nwd_patch, pin_hrnet_pretrained, verify_criterion_state

    pin_hrnet_pretrained()
    if device_str == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)
    use_amp = device.type == "cuda"

    print(
        f"\n[SMOKE] Verifying all 8 models on {device} (nc=1 build + forward + fuse() + Params/GFLOPs + criterion + 1-batch backward)...",
        flush=True,
    )
    x_eval = torch.randn(1, 3, 640, 640, device=device)
    batch = {
        "img": torch.rand(2, 3, 256, 256, device=device),
        "batch_idx": torch.tensor([0, 0, 1], dtype=torch.long, device=device),
        "cls": torch.zeros((3, 1), dtype=torch.float32, device=device),
        "bboxes": torch.tensor(
            [[0.50, 0.50, 0.018, 0.018], [0.28, 0.34, 0.030, 0.025], [0.72, 0.64, 0.045, 0.040]],
            dtype=torch.float32,
            device=device,
        ),
    }

    fused_params: dict[str, int] = {}
    orig_inner_fn = exp28_mod.inner_giou_nwd_loss

    for item in manifest["experiments"]:
        name = item["name"]
        yml = REPO_ROOT / item["yaml"]
        use_inner = bool(item["use_inner_nwd"])

        apply_inner_nwd_patch(use_inner)
        model = RTDETRDetectionModel(str(yml), nc=1, verbose=False)
        train_p = sum(p.numel() for p in model.parameters())
        crit_desc = verify_criterion_state(model, use_inner)

        # 1. Pre-fuse & post-fuse 640x640 forward + Params + GFLOPs
        m_eval = copy.deepcopy(model).to(device).eval()
        with torch.no_grad():
            y_pre = m_eval(x_eval)
            out_pre = y_pre[0] if isinstance(y_pre, (tuple, list)) else y_pre
            assert out_pre.shape == (1, 300, 5), f"{name}: unexpected pre-fuse output shape {out_pre.shape}"
        m_eval.fuse(verbose=False)
        deploy_p = sum(p.numel() for p in m_eval.parameters())
        n_grads = sum(p.numel() for p in m_eval.parameters() if p.requires_grad)
        assert n_grads == 0, f"{name}: expected 0 grads after fuse(), got {n_grads}"
        with torch.no_grad():
            y_post = m_eval(x_eval)
            out_post = y_post[0] if isinstance(y_post, (tuple, list)) else y_post
            assert out_post.shape == (1, 300, 5), f"{name}: unexpected post-fuse output shape {out_post.shape}"
        gflops = compute_exact_gflops(m_eval, imgsz=640)
        del m_eval

        # 2. 1-batch training loss + runtime call-counter proof on `inner_giou_nwd_loss` + backward
        call_counter = {"n": 0}

        def _counted_inner_nwd(*a, **kw):
            call_counter["n"] += 1
            return orig_inner_fn(*a, **kw)

        exp28_mod.inner_giou_nwd_loss = _counted_inner_nwd
        try:
            m_train = model.to(device).train()
            m_train.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
            m_train.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda" if use_amp else "cpu", enabled=use_amp):
                loss, loss_items = m_train.loss(batch)
            total_loss = loss.sum()
            assert torch.isfinite(total_loss) and torch.isfinite(loss_items).all(), f"{name}: non-finite loss!"
            if use_inner:
                assert call_counter["n"] > 0, f"[FATAL] {name}: `inner_giou_nwd_loss` was NEVER called during loss()!"
            else:
                assert call_counter["n"] == 0, f"[FATAL] {name}: `inner_giou_nwd_loss` leaked into native GIoU run!"
            total_loss.backward()
            grads = [p.grad for p in m_train.parameters() if p.grad is not None]
            assert grads and all(torch.isfinite(g).all() for g in grads), f"{name}: non-finite gradients!"
            del m_train
        finally:
            exp28_mod.inner_giou_nwd_loss = orig_inner_fn

        fused_params[name] = deploy_p
        print(
            f"  [PASS] {name:30s} | train={train_p/1e6:5.2f}M -> Params={deploy_p/1e6:5.2f}M ({deploy_p:>8d}) "
            f"| GFLOPs={gflops:5.2f} | {crit_desc} | inner_calls={call_counter['n']}",
            flush=True,
        )

    # Restore clean unpatched state at end of smoke test
    apply_inner_nwd_patch(False)

    # Strict parameter sanity & zero-overhead Imp3 parity checks
    assert round(fused_params["01_Baseline_R18"] / 1e6, 2) == 19.87
    assert round(fused_params["02_Baseline_HRNet"] / 1e6, 2) == 18.06
    assert round(fused_params["03_Imp1_Exp32_Backbone"] / 1e6, 2) == 10.52
    assert round(fused_params["06_Imp1_Imp2_Exp32_HiLoHaar"] / 1e6, 2) == 9.87
    assert fused_params["02_Baseline_HRNet"] == fused_params["05_Imp3_HRNet_InnerNWD"]
    assert fused_params["03_Imp1_Exp32_Backbone"] == fused_params["07_Imp1_Imp3_Exp32_InnerNWD"]
    assert fused_params["06_Imp1_Imp2_Exp32_HiLoHaar"] == fused_params["08_Full_Exp32_All"]
    print("[ALL 8 ORIGINAL-EXP32 MODELS PASSED FORWARD + FUSE + LOSS + BACKWARD SMOKE VERIFICATION]", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp32-full-yaml", type=str, default=None, help="Optional explicit path to full Exp32 YAML")
    parser.add_argument("--smoke", action="store_true", help="Run forward + fuse + Params/GFLOPs + criterion + backward check")
    parser.add_argument("--device", type=str, default="auto", help="Device for --smoke (`auto`, `cuda:0`, or `cpu`)")
    args = parser.parse_args()

    manifest = build_all_configs(args.exp32_full_yaml)
    if args.smoke:
        smoke_test(manifest, device_str=args.device)


if __name__ == "__main__":
    main()
