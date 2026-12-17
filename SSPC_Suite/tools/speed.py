"""Paired latency and throughput of native R18 and the SSPC arms at 640 (TF32 off, cudnn.benchmark off).

Every model starts from the same seed, runs on the same input tensor, and the variants are interleaved in
rounds to cancel clock drift. By default every model is fused for deployment first (model.fuse(): BatchNorms
folded into convolutions, as Ultralytics does for predict/val); --no-fuse times the training graph. Reports median / p90 latency, images per second, parameters and FLOPs counted
by torch.utils.flop_counter (conv, matmul, einsum; the fixed blur and dilated depthwise convolutions are counted as convolutions).
Latency does not depend on the weights, so random initialization is used.
  python SSPC_Suite/tools/speed.py --batch 1 16 --dtype fp32 fp16 --out runs/SSPC/_speed.json
"""

import argparse
import json
import os
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--exps", nargs="+", default=["A0", "A2", "A4", "A5"])
    p.add_argument("--batch", nargs="+", type=int, default=[1, 16])
    p.add_argument("--dtype", nargs="+", choices=("fp32", "fp16"), default=["fp32", "fp16"])
    p.add_argument("--runs", type=int, default=200)
    p.add_argument("--warmup", type=int, default=30)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--no-fuse", action="store_true")
    p.add_argument("--extra", nargs="*", default=[], metavar="NAME=JSON",
                   help='Extra configurations, e.g. M1_S45=\'{"m1": "select", "backbone": [6, 7]}\'')
    p.add_argument("--graph", action="store_true", help="Replay a captured CUDA graph (removes launch overhead, as a deployed engine would)")
    p.add_argument("--device", default="0")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    from UAV_Geometry_8Backbones_Suite.runtime import bind_gpu

    bind_gpu(a.device)
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    import torch
    from torch.utils.flop_counter import FlopCounterMode

    from SSPC_Suite.core import attach, new_params
    from SSPC_Suite.specs import BASE, EXPERIMENTS, resolve
    from ultralytics.nn.tasks import RTDETRDetectionModel

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    dev = torch.device("cuda:0")
    names = [resolve(e) for e in a.exps]
    blocks = {n: EXPERIMENTS[n]["sspc"] for n in names}
    for item in a.extra:
        key, val = item.split("=", 1)
        names.append(key)
        blocks[key] = json.loads(val)
    models = {}
    for n in names:
        torch.manual_seed(0)
        m = RTDETRDetectionModel(str(BASE), nc=1, verbose=False)
        if blocks[n] is not None:
            attach(m, blocks[n], 0)
        m = m.to(dev).eval()
        if not a.no_fuse:
            m.fuse(verbose=False)
        if a.graph:  # fixed 640 input: precompute the anchors (as RT-DETR deployment does); same for every model
            from SSPC_Suite.core import DEFAULTS, SSPCDecoder

            head, cache = m.model[-1], {}
            if type(head) is not SSPCDecoder:  # native query selection indexes with a CPU tensor: not capturable
                probe = torch.rand(1, 3, 640, 640, device=dev)
                with torch.no_grad():
                    ref = m(probe)[0]
                    head.__class__, head.sspc_cfg, head.sspc_codes = SSPCDecoder, dict(DEFAULTS), None
                    if not torch.equal(m(probe)[0], ref):
                        raise RuntimeError("SSPCDecoder with M3 off differs from the native head")
            native = head._generate_anchors

            def cached(shapes, grid_size=0.05, dtype=torch.float32, device="cpu", eps=1e-2, _n=native, _c=cache):
                key = (str(shapes), grid_size, dtype, str(device), eps)
                if key not in _c:
                    _c[key] = _n(shapes, grid_size, dtype, device, eps)
                return _c[key]
            head._generate_anchors = cached
            for mod in m.modules():  # AIFI builds its sin-cos position embedding on the CPU every call
                if hasattr(mod, "build_2d_sincos_position_embedding"):
                    build, pos = mod.build_2d_sincos_position_embedding, {}

                    def cached_pos(*args, _b=build, _p=pos, **kw):
                        key = repr((args, kw))
                        if key not in _p:
                            _p[key] = _b(*args, **kw).to(dev)
                        return _p[key]
                    mod.build_2d_sincos_position_embedding = cached_pos
        models[n] = m
    info = {}
    for n, m in models.items():
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            m(torch.zeros(1, 3, 640, 640, device=dev))
        info[n] = dict(params=sum(p.numel() for p in m.parameters()), sspc_params=new_params(m),
                       gflops=fc.get_total_flops() / 1e9)

    def timed(m, x):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        out = []
        run = lambda: m(x)
        if a.graph:
            with torch.no_grad():
                side = torch.cuda.Stream()
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    for _ in range(3):
                        m(x)
                torch.cuda.current_stream().wait_stream(side)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    m(x)
            run = graph.replay
        with torch.no_grad():
            for i in range(a.warmup + a.runs):
                torch.cuda.synchronize()
                start.record()
                run()
                end.record()
                torch.cuda.synchronize()
                if i >= a.warmup:
                    out.append(start.elapsed_time(end))
        return out

    results = []
    for dt in a.dtype:
        for bs in a.batch:
            g = torch.Generator(device="cpu").manual_seed(1)
            x = torch.rand(bs, 3, 640, 640, generator=g).to(dev)
            if dt == "fp16":
                x = x.half()
            times = {n: [] for n in names}
            for _ in range(a.rounds):
                for n in names:
                    m = models[n].half() if dt == "fp16" else models[n].float()
                    times[n].extend(timed(m, x))
            for n in names:
                t = sorted(times[n])
                med = statistics.median(t)
                results.append(dict(exp=n, dtype=dt, batch=bs, ms_median=med, ms_p90=t[int(0.9 * len(t))],
                                    img_per_s=1000.0 * bs / med, **info[n]))
            for n in names:
                models[n].float()
    ref = {(r["dtype"], r["batch"]): r for r in results if r["exp"] == names[0]}
    for r in results:
        b = ref[(r["dtype"], r["batch"])]
        r["latency_vs_first"] = r["ms_median"] / b["ms_median"] - 1
    report = dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, runs=a.runs * a.rounds,
                  fused=not a.no_fuse, cuda_graph=a.graph, results=results)
    print(f"GPU {report['gpu']}, torch {report['torch']}, fused={report['fused']}, cuda_graph={a.graph}")
    print("| exp | dtype | batch | params (M) | +params | GFLOPs | ms median | ms p90 | img/s | latency vs first |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in results:
        print(f"| {r['exp']} | {r['dtype']} | {r['batch']} | {r['params'] / 1e6:.3f} | {r['sspc_params'] / 1e3:.0f}k | "
              f"{r['gflops']:.2f} | {r['ms_median']:.2f} | {r['ms_p90']:.2f} | {r['img_per_s']:.1f} | "
              f"{100 * r['latency_vs_first']:+.1f}% |")
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
