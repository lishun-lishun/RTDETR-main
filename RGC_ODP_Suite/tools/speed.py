"""Low-VRAM paired fused latency & GFLOPs benchmark for RGC_ODP_Suite (FP32 b1, FP16 b1, FP16 b8).

Runs one candidate paired against native R18 at a time (<1 GB VRAM) to prevent WDDM paging on 8 GB GPUs.
Usage:
  python RGC_ODP_Suite/tools/speed.py --device 0 --rounds 6 --out RGC_ODP_Suite/speed_5060ti.json
"""

import argparse
import copy
import gc
import json
import os
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from RGC_ODP_Suite.core import attach  # noqa: E402
from RGC_ODP_Suite.specs import ARMS, BASE, FACTORIAL_ARMS  # noqa: E402
from UAV_Geometry_8Backbones_Suite.runtime import bind_gpu  # noqa: E402


def build_fused(cfg, seed=0):
    import torch
    from torch.utils.flop_counter import FlopCounterMode
    from ultralytics.nn.tasks import RTDETRDetectionModel
    from ultralytics.utils import DEFAULT_CFG

    torch.manual_seed(seed)
    m = RTDETRDetectionModel(str(BASE), nc=1, verbose=False)
    m.args = DEFAULT_CFG
    if cfg is not None:
        attach(m, cfg, seed=seed)
    train_params = sum(p.numel() for p in m.parameters())
    mf = copy.deepcopy(m).cuda().eval()
    del m
    mf.fuse(verbose=False)
    deploy_params = sum(p.numel() for p in mf.parameters())
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        mf(torch.zeros(1, 3, 640, 640, device="cuda"))
    gflops = fc.get_total_flops() / 1e9
    return mf, train_params, deploy_params, gflops


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="0")
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--iters-b1", type=int, default=45)
    p.add_argument("--iters-b8", type=int, default=25)
    p.add_argument("--out", type=Path)
    a = p.parse_args()

    bind_gpu(a.device)
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False

    print(f"GPU: {torch.cuda.get_device_name(0)} | torch {torch.__version__} | fused 640x640 | {a.rounds} interleaved paired rounds")
    records = []
    modes = (("fp32", 1, a.iters_b1), ("fp16", 1, a.iters_b1), ("fp16", 8, a.iters_b8))

    # Measure baseline metadata first
    m_base, tp0, dp0, gf0 = build_fused(None)
    del m_base
    print(f"{'B_Baseline':<18} deploy {dp0/1e6:6.2f}M (train {tp0/1e6:6.2f}M) {gf0:6.2f}G (reference)")

    for arm in FACTORIAL_ARMS[1:]:
        torch.cuda.empty_cache()
        gc.collect()
        m0, _, _, _ = build_fused(None)
        mc, tp, dp, gf = build_fused(ARMS[arm])
        row = dict(arm=arm, train_params=tp, deploy_params=dp, gflops=round(gf, 4), modes={})
        parts = []
        for dt, bs, iters in modes:
            torch.cuda.empty_cache()
            m0 = m0.half() if dt == "fp16" else m0.float()
            mc = mc.half() if dt == "fp16" else mc.float()
            x = torch.rand(bs, 3, 640, 640, device="cuda")
            x = x.half() if dt == "fp16" else x
            # Initial JIT warmup before timed rounds
            with torch.no_grad():
                for _ in range(5):
                    m0(x)
                    mc(x)
                torch.cuda.synchronize()
                t0, tc = [], []
                for r in range(a.rounds):
                    order = ((m0, t0), (mc, tc)) if r % 2 == 0 else ((mc, tc), (m0, t0))
                    for mod, bucket in order:
                        samples = []
                        for k in range(iters + 8):
                            ev0 = torch.cuda.Event(enable_timing=True)
                            ev1 = torch.cuda.Event(enable_timing=True)
                            torch.cuda.synchronize()
                            ev0.record()
                            mod(x)
                            ev1.record()
                            torch.cuda.synchronize()
                            if k >= 8:
                                samples.append(ev0.elapsed_time(ev1))
                        bucket.append(statistics.median(samples))
            pcts = sorted(100.0 * (c / b - 1.0) for c, b in zip(tc, t0))
            med_c, med_0, med_pct = statistics.median(tc), statistics.median(t0), statistics.median(pcts)
            row["modes"][f"{dt}_b{bs}"] = dict(
                cand_ms=round(med_c, 3),
                base_ms=round(med_0, 3),
                delta_pct_median=round(med_pct, 2),
                delta_pct_range=[round(pcts[0], 2), round(pcts[-1], 2)],
            )
            parts.append(f"{dt} b{bs} {med_c:5.2f}/{med_0:5.2f}ms ({med_pct:+5.1f}%)")
            del x
        records.append(row)
        del m0, mc
        print(f"{arm:<18} deploy {dp/1e6:6.2f}M (train {tp/1e6:6.2f}M) {gf:6.2f}G | " + " | ".join(parts), flush=True)

    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(
            json.dumps(
                dict(
                    gpu=torch.cuda.get_device_name(0),
                    torch=str(torch.__version__),
                    rounds=a.rounds,
                    baseline=dict(train_params=tp0, deploy_params=dp0, gflops=round(gf0, 4)),
                    candidates=records,
                ),
                indent=2,
            ),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
