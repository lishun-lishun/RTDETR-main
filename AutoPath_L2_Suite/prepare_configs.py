#!/usr/bin/env python3
"""Generate YAML configs for AutoPath-L2 V1 (01, 02) & V2 (03, 04) with 100% matched Neck/Head,
and optionally run full --smoke verification (gradients + LUT + simulated pruning + fuse + roundtrip).
"""
import argparse
import copy
import os
import sys
import tempfile
from pathlib import Path

import yaml

SUITE_DIR = Path(__file__).resolve().parent
REPO_ROOT = SUITE_DIR.parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(REPO_ROOT / ".yolo"))
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".yolo"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)

EXP32_SRCS = [
    "Exp32_Original_8Exp_Suite/configs/03_Imp1_Exp32_Backbone.yaml",
    "Exp32_Demand_Fusion/snapshots/slim_exp32.yaml",
    "RTDETR_Exp31_32_Ablation/configs/04_imp1_exp32_hrnetrepstarfast.yaml",
]
HRNET_SRCS = [
    "Exp32_Original_8Exp_Suite/configs/02_Baseline_HRNet.yaml",
    "RTDETR_Exp31_32_Ablation/configs/02_baseline_hrnet.yaml",
    "RTDETR_NewBackbone_Suite/configs/02_Baseline_HRNet.yaml",
]

SPECS = [
    {
        "name": "01_AutoPathL2_Exp32",
        "version": "v1",
        "src_candidates": EXP32_SRCS,
        "backbone_cls": "AutoPathExp32",
        # [pretrained, target_cost_ratio, lambda_target, lambda_l1, init_logit]
        "backbone_args": [True, 0.68, 0.35, 0.015, 1.2],
    },
    {
        "name": "02_AutoPathL2_HRNet",
        "version": "v1",
        "src_candidates": HRNET_SRCS,
        "backbone_cls": "AutoPathHRNet",
        "backbone_args": [True, 0.58, 0.35, 0.015, 1.2],
    },
    {
        "name": "03_AutoPathL2V2_Exp32",
        "version": "v2",
        "src_candidates": EXP32_SRCS,
        "backbone_cls": "AutoPathV2Exp32",
        # [pretrained, target_cost_ratio, lambda_target, lambda_l1, lambda_synergy, lambda_hf, hr_cost_scale, init_logit]
        "backbone_args": [True, 0.65, 0.45, 0.02, 0.05, 0.02, 0.55, 1.0],
    },
    {
        "name": "04_AutoPathL2V2_HRNet",
        "version": "v2",
        "src_candidates": HRNET_SRCS,
        "backbone_cls": "AutoPathV2HRNet",
        "backbone_args": [True, 0.55, 0.45, 0.02, 0.05, 0.02, 0.55, 1.0],
    },
]


def build_configs() -> list:
    cfg_dir = SUITE_DIR / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    generated = []
    for spec in SPECS:
        src_path = next((REPO_ROOT / c for c in spec["src_candidates"] if (REPO_ROOT / c).is_file()), None)
        if src_path is None:
            raise FileNotFoundError(f"Could not find base YAML for {spec['name']}: {spec['src_candidates']}")
        cfg = yaml.safe_load(src_path.read_text(encoding="utf-8"))
        cfg["backbone"][0] = [-1, 1, spec["backbone_cls"], list(spec["backbone_args"])]
        out_path = cfg_dir / f"{spec['name']}.yaml"
        out_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        print(f"[CONFIG] {out_path.relative_to(REPO_ROOT)}  (from {src_path.relative_to(REPO_ROOT)})")
        generated.append((spec["name"], spec["version"], out_path))
    return generated


def _first_tensor(out):
    import torch

    if isinstance(out, torch.Tensor):
        return out
    if isinstance(out, (list, tuple)):
        for item in out:
            t = _first_tensor(item)
            if t is not None:
                return t
    return None


def run_smoke(generated: list, device_str: str = "cuda:0", imgsz: int = 128) -> None:
    import torch
    import ultralytics.nn.tasks  # noqa: F401
    from AutoPath_L2_Suite import (
        AutoNodeBlock,
        AutoNodeBlockV2,
        AutoPathHRModule,
        AutoPathHRModuleV2,
        calibrate_deploy_latency_lut,
        collect_autopath_stats,
        collect_autopath_v2_stats,
        compute_autopath_loss,
        compute_autopath_v2_loss,
        register_autopath_backbones,
        sync_autopath_v2_to_ema,
        update_autopath_v2_schedule,
    )
    from ultralytics import RTDETR
    from ultralytics.nn.tasks import RTDETRDetectionModel
    from ultralytics.utils.torch_utils import ModelEMA, get_flops

    register_autopath_backbones()
    dev = torch.device(device_str if (device_str == "cpu" or torch.cuda.is_available()) else "cpu")
    torch.backends.cudnn.allow_tf32 = False
    print(f"\n[SMOKE] Running V1 + V2 verification on {dev} (imgsz={imgsz}) ...")

    for name, ver, cfg_path in generated:
        print(f"\n--- Verifying {name} ({ver.upper()}) ---")
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if not (REPO_ROOT / "weights" / "hrnetv2_w18-8cb57bb9.pth").is_file() and not os.environ.get("RTHRNET_PRETRAINED"):
            cfg["backbone"][0][3][0] = False
        model = RTDETRDetectionModel(cfg, nc=1, verbose=False).to(dev)
        model.train()
        ema = ModelEMA(model)

        if ver == "v2":
            lut = calibrate_deploy_latency_lut(model, dev, batch=2)
            sync_autopath_v2_to_ema(model, ema.ema)
            print(f"  [LUT OK] Calibrated {len(lut)} deploy-state node/edge archetypes on {dev}")
            update_autopath_v2_schedule(model, epoch=25)
            sync_autopath_v2_to_ema(model, ema.ema)

        x = torch.randn(2, 3, imgsz, imgsz, device=dev)
        batch = {
            "img": x,
            "batch_idx": torch.tensor([0.0, 1.0], device=dev),
            "cls": torch.zeros((2, 1), device=dev),
            "bboxes": torch.tensor([[0.5, 0.5, 0.1, 0.1], [0.3, 0.4, 0.08, 0.08]], device=dev),
        }
        det_loss, _ = model.loss(batch)
        cost_loss = compute_autopath_v2_loss(model, epoch=25) if ver == "v2" else compute_autopath_loss(model, epoch=25)
        assert cost_loss is not None and cost_loss.requires_grad, "AutoPath cost loss missing grad!"
        (det_loss.sum() + cost_loss).backward()
        ema.update(model)

        node_cls = AutoNodeBlockV2 if ver == "v2" else AutoNodeBlock
        mod_cls = AutoPathHRModuleV2 if ver == "v2" else AutoPathHRModule
        node_grads = [
            m.logit.grad is not None and m.logit.grad.abs().item() > 0
            for m in model.modules()
            if isinstance(m, node_cls) and m.logit is not None
        ]
        edge_grads = [
            m.edge_logits.grad is not None and m.edge_logits.grad.abs().sum().item() > 0
            for m in model.modules()
            if isinstance(m, mod_cls) and m.edge_logits is not None
        ]
        assert len(node_grads) > 0 and all(node_grads), f"Missing node grads: {sum(node_grads)}/{len(node_grads)}"
        assert len(edge_grads) > 0 and all(edge_grads), f"Missing edge grads: {sum(edge_grads)}/{len(edge_grads)}"
        print(f"  [GRAD OK] nodes={sum(node_grads)}/{len(node_grads)}, edge_modules={sum(edge_grads)}/{len(edge_grads)}")

        model.eval()
        with torch.no_grad():
            n_idx = 0
            for m in model.modules():
                if isinstance(m, node_cls) and m.logit is not None:
                    if n_idx % 2 == 0:
                        m.logit.fill_(-2.5)
                    n_idx += 1
                elif isinstance(m, mod_cls) and m.edge_logits is not None:
                    for k in range(len(m.edge_logits)):
                        if k % 2 == 0:
                            m.edge_logits[k] = -2.5

        if ver == "v2":
            update_autopath_v2_schedule(model, epoch=95)  # verify topology freeze phase
            sync_autopath_v2_to_ema(model, ema.ema)
            ema.update(model)  # verify int8 frozen_mask is immune to EMA decay
            ema_stats = collect_autopath_v2_stats(ema.ema)
            mod_stats = collect_autopath_v2_stats(model)
            assert ema_stats["nodes_active"] == mod_stats["nodes_active"] and ema_stats["edges_active"] == mod_stats["edges_active"], "EMA topology diverged from frozen model!"

        stats_pre = collect_autopath_v2_stats(model) if ver == "v2" else collect_autopath_stats(model)
        params_pre = sum(p.numel() for p in model.parameters()) / 1e6
        layers_pre = len(list(model.modules()))

        x_eval = torch.randn(1, 3, imgsz, imgsz, device=dev)
        with torch.inference_mode():
            y_pre = _first_tensor(model(x_eval)).clone()
            fused = copy.deepcopy(model).eval()
            fused.fuse()
            y_post = _first_tensor(fused(x_eval))
            max_err = (y_pre.float() - y_post.float()).abs().max().item()

        params_post = sum(p.numel() for p in fused.parameters()) / 1e6
        layers_post = len(list(fused.modules()))
        flops_post = float(get_flops(copy.deepcopy(fused).cpu().float(), imgsz=640))
        if flops_post <= 0.0:
            try:
                from torch.utils.flop_counter import FlopCounterMode

                m_cpu = copy.deepcopy(fused).cpu().float().eval()
                with torch.no_grad(), FlopCounterMode(display=False) as fc:
                    _ = m_cpu(torch.zeros((1, 3, 640, 640), dtype=torch.float32))
                flops_post = float(fc.get_total_flops()) / 1e9
            except Exception:
                pass
        assert params_post < params_pre and layers_post < layers_pre, "fuse() did not physically prune nodes/paths!"
        assert max_err < 1e-3, f"Pre/post fuse mismatch too large: {max_err}"
        print(
            f"  [PRUNE+FUSE OK] nodes={stats_pre['nodes_active']}/{stats_pre['nodes_total']}, "
            f"edges={stats_pre['edges_active']}/{stats_pre['edges_total']} | "
            f"Params: {params_pre:.2f}M -> {params_post:.2f}M | "
            f"Modules: {layers_pre} -> {layers_post} | GFLOPs@640={flops_post:.2f} | max_err={max_err:.2e}"
        )

        with tempfile.TemporaryDirectory() as td:
            ckpt_p = Path(td) / f"{name}.pt"
            torch.save({"model": copy.deepcopy(model).cpu(), "ema": None, "epoch": 1}, ckpt_p)
            loaded = RTDETR(str(ckpt_p))
            loaded.model.fuse()
            params_rt = sum(p.numel() for p in loaded.model.parameters()) / 1e6
            assert abs(params_rt - params_post) < 1e-4, f"Roundtrip params mismatch: {params_rt} vs {params_post}"
        print(f"  [ROUNDTRIP OK] Standard RTDETR(ckpt) -> model.fuse() directly yields {params_rt:.2f}M pruned model!")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true", help="Run full V1+V2 gradient + LUT + pruning + fuse + roundtrip verification.")
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--imgsz", type=int, default=128)
    args = p.parse_args()

    generated = build_configs()
    if args.smoke:
        run_smoke(generated, device_str=args.device, imgsz=args.imgsz)


if __name__ == "__main__":
    main()
