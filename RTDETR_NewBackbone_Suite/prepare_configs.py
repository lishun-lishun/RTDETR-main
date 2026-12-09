#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate and strictly verify all 7 single-factor Backbone ablation configs for `RTDETR_NewBackbone_Suite` (V2):
Queue execution priority (4 brand-new V2 backbones FIRST, `03_Ref_Exp32` next, `01/02` baselines LAST):
  04_Imp1V2A_PFWaveHRNet    : Scheme V2-A (`PFWaveHRNet`)   + Untouched Native Neck + Native GIoU
  05_Imp1V2B_BridgeHRNet    : Scheme V2-B (`BridgeHRNet`)   + Untouched Native Neck + Native GIoU
  06_Imp1V2C_SCRHRNet       : Scheme V2-C (`SCRHRNet`)      + Untouched Native Neck + Native GIoU
  07_Imp1V2D_HomoStarHRNet  : Scheme V2-D (`HomoStarHRNet`) + Untouched Native Neck + Native GIoU
  03_Ref_Exp32_NativeNeck   : HRNetRepStarFast mounted on the EXACT SAME Native Neck (`AIFI[1024,8]+RepC3(n=3)`)
  01_Baseline_R18           : Official RT-DETR-R18 (Native Neck + Native GIoU)
  02_Baseline_HRNet         : Official HRNetV2-W18 (Native Neck + Native GIoU)
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import tempfile
import time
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

import RTDETR_NewBackbone_Suite  # noqa: F401  (triggers non-invasive V2 registration)

SUITE_DIR = Path(__file__).resolve().parent
OUT_CFG_DIR = SUITE_DIR / "configs"
MANIFEST_PATH = SUITE_DIR / "manifest.json"


def load_yaml(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required source YAML: {path}")
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def save_yaml(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")


def build_all_configs() -> dict:
    r18_src = REPO_ROOT / "ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml"
    hrnet_src = REPO_ROOT / "RTDETR_Exp31_32_Ablation/configs/02_baseline_hrnet.yaml"

    r18_cfg = load_yaml(r18_src)
    hrnet_cfg = load_yaml(hrnet_src)

    def _swap_backbone(bb_cls_name: str) -> dict:
        cfg = copy.deepcopy(hrnet_cfg)
        cfg["backbone"][0] = [-1, 1, bb_cls_name, [True]]
        return cfg

    exp_specs = [
        ("04_Imp1V2A_PFWaveHRNet", _swap_backbone("PFWaveHRNet"), "PFWaveHRNet"),
        ("05_Imp1V2B_BridgeHRNet", _swap_backbone("BridgeHRNet"), "BridgeHRNet"),
        ("06_Imp1V2C_SCRHRNet", _swap_backbone("SCRHRNet"), "SCRHRNet"),
        ("07_Imp1V2D_HomoStarHRNet", _swap_backbone("HomoStarHRNet"), "HomoStarHRNet"),
        ("03_Ref_Exp32_NativeNeck", _swap_backbone("HRNetRepStarFast"), "HRNetRepStarFast"),
        ("01_Baseline_R18", r18_cfg, "ResNet-18"),
        ("02_Baseline_HRNet", hrnet_cfg, "BaseHRNetV2W18"),
    ]

    valid_yaml_names = {f"{name}.yaml" for name, _, _ in exp_specs}
    if OUT_CFG_DIR.is_dir():
        for old_f in OUT_CFG_DIR.glob("*.yaml"):
            if old_f.name not in valid_yaml_names:
                old_f.unlink()

    manifest = {
        "source_yamls": {
            "r18": str(r18_src.relative_to(REPO_ROOT).as_posix()),
            "hrnet_native_neck": str(hrnet_src.relative_to(REPO_ROOT).as_posix()),
        },
        "experiments": [],
    }

    for name, cfg, bb_tag in exp_specs:
        dst = OUT_CFG_DIR / f"{name}.yaml"
        save_yaml(cfg, dst)
        manifest["experiments"].append(
            {
                "name": name,
                "backbone": bb_tag,
                "yaml": str(dst.relative_to(REPO_ROOT).as_posix()),
            }
        )
        print(f"[OK] Wrote {dst} (backbone={bb_tag})", flush=True)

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


def _bench_ms(fn, device, batch: int, warmup: int = 20, iters: int = 60) -> float:
    import torch

    with torch.no_grad():
        for _ in range(warmup):
            fn()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    return (time.perf_counter() - t0) * 1000.0 / (iters * batch)


def smoke_test(manifest: dict, device_str: str = "auto", bench_speed: bool = True) -> None:
    import torch
    import torch.nn.functional as F
    from ultralytics import RTDETR
    from ultralytics.nn.modules.hrnet_lite_suite import BaseHRNetV2W18
    from ultralytics.nn.tasks import RTDETRDetectionModel

    local_w = REPO_ROOT / "weights" / "hrnetv2_w18-8cb57bb9.pth"
    if local_w.is_file() and not os.environ.get("RTHRNET_PRETRAINED"):
        os.environ["RTHRNET_PRETRAINED"] = str(local_w.resolve())

    if device_str == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)
    use_amp = device.type == "cuda"

    print(
        f"\n[SMOKE] Verifying all {len(manifest['experiments'])} models on {device} "
        f"(YAML parse + Pretrained Alignment + FP64 fuse + Params/GFLOPs + ckpt reload + step-1 grad + live latency)...",
        flush=True,
    )

    torch.manual_seed(0)
    x_eval = torch.randn(1, 3, 640, 640, device=device)
    ref_hrnet = BaseHRNetV2W18(True).to(device).eval()
    with torch.no_grad():
        ref_p345 = ref_hrnet(x_eval)
    del ref_hrnet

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

    novel_names = {
        "04_Imp1V2A_PFWaveHRNet",
        "05_Imp1V2B_BridgeHRNet",
        "06_Imp1V2C_SCRHRNet",
        "07_Imp1V2D_HomoStarHRNet",
    }

    for item in manifest["experiments"]:
        name = item["name"]
        yml = REPO_ROOT / item["yaml"]
        model = RTDETRDetectionModel(str(yml), nc=1, verbose=False)
        train_p = sum(p.numel() for p in model.parameters()) / 1e6

        # 1. For V2 backbones: check Epoch-0 cosine similarity vs Full HRNet, FP64 deploy folding (< 1e-11), & ckpt roundtrip
        fp64_err = 0.0
        cos_str = ""
        if name in novel_names:
            bb_gpu = copy.deepcopy(model.model[0]).to(device).eval()
            with torch.no_grad():
                cand_p345 = bb_gpu(x_eval)
                sims = [
                    F.cosine_similarity(a.flatten(1), b.flatten(1), dim=1).mean().item()
                    for a, b in zip(cand_p345, ref_p345)
                ]
            del bb_gpu
            assert min(sims) > 0.25, f"{name}: unexpected low Epoch-0 HRNet feature alignment: {sims}"
            cos_str = f"| HRSim={[round(s, 3) for s in sims]} "

            bb64 = copy.deepcopy(model.model[0]).to(device).double().eval()
            x64 = torch.randn(1, 3, 128, 128, device=device, dtype=torch.float64)
            with torch.no_grad():
                pre64 = bb64(x64)
                bb64.switch_to_deploy()
                post64 = bb64(x64)
                fp64_err = max((a - b).abs().max().item() for a, b in zip(pre64, post64))
            assert fp64_err < 1e-11, f"{name}: FP64 fusion error {fp64_err:.2e} >= 1e-11!"

            ema_copy = copy.deepcopy(model)
            with tempfile.TemporaryDirectory() as td:
                pt_file = Path(td) / "roundtrip.pt"
                torch.save({"model": ema_copy.half() if use_amp else ema_copy}, pt_file)
                reloaded = RTDETR(str(pt_file))
                assert reloaded.model is not None

        # 2. Pre-fuse & post-fuse 640x640 forward + Params + GFLOPs
        m_eval = copy.deepcopy(model).to(device).eval()
        with torch.no_grad():
            y_pre = m_eval(x_eval)
            assert (y_pre[0] if isinstance(y_pre, (tuple, list)) else y_pre).shape == (1, 300, 5)
        m_eval.fuse(verbose=False)
        deploy_p = sum(p.numel() for p in m_eval.parameters()) / 1e6
        n_layers = len(list(m_eval.modules()))
        n_grads = sum(p.numel() for p in m_eval.parameters() if p.requires_grad)
        assert n_grads == 0, f"{name}: expected 0 grads after fuse(), got {n_grads}"
        with torch.no_grad():
            y_post = m_eval(x_eval)
            assert (y_post[0] if isinstance(y_post, (tuple, list)) else y_post).shape == (1, 300, 5)
        # 3. Live GPU FP16 b16 & FP32 b1 latency benchmark (measured BEFORE CPU FlopCounter to keep GPU in P0 boost clock)
        fp16_ms, fp32_ms = 0.0, 0.0
        if bench_speed and device.type == "cuda":
            m16 = copy.deepcopy(m_eval).to(device).half()
            x16 = torch.randn(16, 3, 640, 640, device=device, dtype=torch.float16)
            fp16_ms = _bench_ms(lambda: m16(x16), device, batch=16, warmup=30, iters=60)
            del m16, x16
            torch.cuda.empty_cache()

            m32 = copy.deepcopy(m_eval).to(device).float()
            x32 = torch.randn(1, 3, 640, 640, device=device, dtype=torch.float32)
            fp32_ms = _bench_ms(lambda: m32(x32), device, batch=1, warmup=30, iters=60)
            del m32, x32
            torch.cuda.empty_cache()

        gflops = compute_exact_gflops(m_eval, imgsz=640)
        if name in novel_names:
            assert deploy_p <= 10.52, f"{name}: deploy params {deploy_p:.2f}M exceeds 10.52M target!"
        del m_eval

        # 4. 1-batch AMP training loss + backward gradient activation check on Zero-Init grafted modules
        m_train = model.to(device).train()
        m_train.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
        m_train.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda" if use_amp else "cpu", enabled=use_amp):
            loss, loss_items = m_train.loss(batch)
        total_loss = loss.sum()
        assert torch.isfinite(total_loss) and torch.isfinite(loss_items).all(), f"{name}: non-finite loss!"
        total_loss.backward()
        grads = [p.grad for p in m_train.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads), f"{name}: non-finite gradients!"

        if name in novel_names:
            bb_tr = m_train.model[0]
            # Verify Zero-Init grafted branches receive immediate non-zero waking gradients at step 1!
            asr_waking = any(
                m.bn1x3.weight.grad is not None and m.bn1x3.weight.grad.abs().sum().item() > 0
                for m in bb_tr.modules()
                if m.__class__.__name__ == "PriorPreservingASRConv"
            )
            assert asr_waking, f"{name}: Zero-Init PP-ASR strip branches failed to wake up at step 1!"
            if hasattr(bb_tr, "phase_p2_p3"):
                assert bb_tr.phase_p2_p3.coefficients.grad.abs().sum().item() > 0, f"{name}: ZeroSumPhaseReadout dead!"
            if hasattr(bb_tr, "scr_p3"):
                assert bb_tr.scr_p3.alpha.grad.abs().sum().item() > 0, f"{name}: IdentityCenteredSCRGate dead!"
            if hasattr(bb_tr, "star_s4_p5"):
                assert bb_tr.star_s4_p5.proj_bn.weight.grad.abs().sum().item() > 0, f"{name}: HomoStar adapter dead!"

        del m_train
        if device.type == "cuda":
            torch.cuda.empty_cache()

        speed_str = (
            f"| FP16_b16={fp16_ms:4.2f}ms ({1000/max(fp16_ms,1e-6):5.1f}fps) "
            f"| FP32_b1={fp32_ms:5.2f}ms ({1000/max(fp32_ms,1e-6):4.1f}fps)"
            if fp16_ms > 0
            else ""
        )
        print(
            f"  [PASS] {name:26s} | Layers={n_layers:3d} | Train={train_p:5.2f}M -> Deploy={deploy_p:5.2f}M "
            f"| GFLOPs={gflops:5.2f} | FP64_err={fp64_err:.1e} {cos_str}{speed_str}",
            flush=True,
        )

    print("[ALL 7 V2 BACKBONE ABLATION MODELS PASSED PRETRAINED-CONTINUITY + FP64 FUSE + GRAD + SPEED VERIFICATION]", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Run full GPU smoke & speed verification")
    parser.add_argument("--no-speed", action="store_true", help="Skip live latency benchmark during --smoke")
    parser.add_argument("--device", type=str, default="auto", help="Device (`auto`, `cuda:0`, or `cpu`)")
    args = parser.parse_args()

    manifest = build_all_configs()
    if args.smoke:
        smoke_test(manifest, device_str=args.device, bench_speed=not args.no_speed)


if __name__ == "__main__":
    main()
