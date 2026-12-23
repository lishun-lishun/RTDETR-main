"""Same-GPU cost table: params, GFLOPs, training peak memory (FP32, batch 8, one step) and eval latency (fused, FP16, b1 / b8).
Arms are timed in alternation (rounds x runs). usage: python ContextRefine_Suite/tools/speed.py [--device 0] [--out file.json]"""
import argparse
import json
import os
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

ARMS = {  # name: (yaml, context-refine cfg, PCD sites)
    "R18": ("rtdetr-r18.yaml", None, ()),
    "R34": ("rtdetr-r34.yaml", None, ()),
    "+M2": ("rtdetr-r18.yaml", dict(m2=True), ()),
    "+M3": ("rtdetr-r18.yaml", dict(m3=True), ()),
    "+M2+M3": ("rtdetr-r18.yaml", dict(m2=True, m3=True), ()),
    "+M3x2": ("rtdetr-r18.yaml", dict(m3=True, steps=2), ()),  # two PAR stages
    "+PCD-X+M3": ("rtdetr-r18.yaml", dict(m3=True), ("stem:peak",)),
    "+PCD-X": ("rtdetr-r18.yaml", None, ("stem:peak",)),  # PCD peak mode at the first conv (arm X)
    "+PCD-A": ("rtdetr-r18.yaml", None, ("stem",)),  # PCD gated, first conv (arm A)
    "+PCD-AA": ("rtdetr-r18.yaml", None, ("stem", "s3")),  # PCD gated at both sites (arm AA)
    "+PCD-XX": ("rtdetr-r18.yaml", None, ("stem:peak", "s3:peak")),  # PCD peak mode at both sites (arm XX)
    "+PCD-X+M2+M3": ("rtdetr-r18.yaml", dict(m2=True, m3=True), ("stem:peak",)),
    "+PCD-AA+M2+M3": ("rtdetr-r18.yaml", dict(m2=True, m3=True), ("stem", "s3")),
    "+PCD-XX+M2+M3": ("rtdetr-r18.yaml", dict(m2=True, m3=True), ("stem:peak", "s3:peak")),
    "+PCD-XX+M3": ("rtdetr-r18.yaml", dict(m3=True), ("stem:peak", "s3:peak")),
}


def build(name):
    import torch

    from ContextRefine_Suite import core
    from PhaseStem_Suite import pcd
    from ultralytics.nn.tasks import RTDETRDetectionModel
    yaml, cfg, sites = ARMS[name]
    torch.manual_seed(0)
    m = RTDETRDetectionModel(f"ultralytics/cfg/models/rt-detr/{yaml}", nc=1, verbose=False)
    if "stem" in sites or "stem:peak" in sites:
        pcd.convert(m.model[0], "peak" if "stem:peak" in sites else "adaptive")
    if "s3" in sites or "s3:peak" in sites:
        pcd.convert(m.model[5].blocks[0].branch2a, "peak" if "s3:peak" in sites else "adaptive")
    if cfg:
        core.attach(m, cfg)
    return m


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arms", nargs="+", default=list(ARMS))
    p.add_argument("--runs", type=int, default=100)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--device", default="0")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    from UAV_Geometry_8Backbones_Suite.runtime import bind_gpu
    bind_gpu(a.device)
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    import torch
    from torch.utils.flop_counter import FlopCounterMode
    from ultralytics.cfg import DEFAULT_CFG
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    dev = torch.device("cuda:0")
    info, models = {}, {}
    g = torch.Generator().manual_seed(1)
    n = 8
    tb = dict(img=torch.rand(n, 3, 640, 640, generator=g).to(dev), cls=torch.zeros(n, 1, device=dev),
              bboxes=torch.cat([torch.rand(n, 2, generator=g) * 0.6 + 0.2, torch.rand(n, 2, generator=g) * 0.02 + 0.005], 1).to(dev),
              batch_idx=torch.arange(n, dtype=torch.float32, device=dev))
    for name in a.arms:
        m = build(name).to(dev)
        m.args = DEFAULT_CFG
        m.train()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        loss, _ = m.loss(tb)
        loss.sum().backward()
        peak = torch.cuda.max_memory_allocated() / 2 ** 20
        m.zero_grad(set_to_none=True)
        m = m.eval()
        m.fuse(verbose=False)
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            m(torch.zeros(1, 3, 640, 640, device=dev))
        info[name] = dict(params=sum(q.numel() for q in m.parameters()), gflops=fc.get_total_flops() / 1e9, train_peak_mb=peak)
        models[name] = m.half()
        del loss
    torch.cuda.synchronize()
    torch.cuda.empty_cache()  # release the training-step cache: otherwise b8 timing pays allocator traffic (seen: R18 b8 30 -> 105 ms)

    def timed(m, x):
        s, e, out = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True), []
        with torch.no_grad():
            for i in range(a.warmup + a.runs):
                torch.cuda.synchronize()
                s.record()
                m(x)
                e.record()
                torch.cuda.synchronize()
                if i >= a.warmup:
                    out.append(s.elapsed_time(e))
        return out

    res = {}
    for bs in (1, 8):
        x = torch.rand(bs, 3, 640, 640, generator=torch.Generator().manual_seed(2)).to(dev).half()
        t = {k: [] for k in a.arms}
        for _ in range(a.rounds):
            for k in a.arms:
                t[k].extend(timed(models[k], x))
        for k in a.arms:
            res[k, bs] = statistics.median(t[k])
    print(f"GPU {torch.cuda.get_device_name(0)}, torch {torch.__version__}, fused eval FP16, warmup {a.warmup}, "
          f"{a.rounds} x {a.runs} alternated runs; training peak = FP32, batch 8, 640, one forward + backward")
    print("| arm | params (M) | GFLOPs | train peak (MB) | FP16 b1 ms | vs R18 | FP16 b8 ms | vs R18 |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    rows = []
    for k in a.arms:
        r = dict(arm=k, **info[k], b1=res[k, 1], b8=res[k, 8])
        r["b1_vs"], r["b8_vs"] = r["b1"] / res["R18", 1] - 1, r["b8"] / res["R18", 8] - 1
        rows.append(r)
        print(f"| {k} | {r['params'] / 1e6:.3f} | {r['gflops']:.2f} | {r['train_peak_mb']:.0f} | {r['b1']:.2f} | {100 * r['b1_vs']:+.1f}% | "
              f"{r['b8']:.2f} | {100 * r['b8_vs']:+.1f}% |")
    if a.out:
        a.out.write_text(json.dumps(dict(gpu=torch.cuda.get_device_name(0), rows=rows), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
