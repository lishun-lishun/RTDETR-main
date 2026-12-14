"""Zero-training structure, budget and paired-timing gate for the frontier R18 suite.

For every model (native R18 + F1..F7), on the same GPU and process:
  - deploy-state params, GFLOPs (torch.utils.flop_counter, same counter for R18), conv op count,
  - backbone-only params and GFLOPs,
  - fuse() equivalence on the decoder inputs and main output (DEConv branches collapsed),
  - inference activation memory (peak allocated minus weights) at FP16 b1 and FP16 b16,
  - paired CUDA-event timing vs native R18 in alternating order: FP16 b16, FP16 b1, FP32 b1,
  - training cost: one AdamW step at batch 8, FP32, real RT-DETR loss: ms/iter and peak memory.

Usage (repository root, one idle GPU):
    python -u UAV_Frontier_R18_Suite/speed_gate.py --device 0
    python -u UAV_Frontier_R18_Suite/speed_gate.py --device 0 --structure-only
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from UAV_Geometry_8Backbones_Suite.runtime import bind_gpu
from UAV_Frontier_R18_Suite import specs

R18 = specs.R18
MODES = (("fp16_b16", 16, "half"), ("fp16_b1", 1, "half"), ("fp32_b1", 1, "float"))


def flops(model, x):
    from torch.utils.flop_counter import FlopCounterMode
    import torch
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        model(x)
    return fc.get_total_flops() / 1e9


def conv_ops(model):
    import torch
    return sum(isinstance(m, torch.nn.Conv2d) for m in model.modules())


def calibrate_bn(model):
    """Disposable timing copy only: give BN finite statistics. Never used on trained checkpoints.

    Only BatchNorm layers enter train mode; the decoder stays in eval so no denoising GT is needed.
    """
    import torch
    model.eval()
    with torch.no_grad():
        for layer in model.modules():
            if isinstance(layer, torch.nn.BatchNorm2d):
                layer.momentum = 0.5
                layer.train()
        model.predict(torch.rand(2, 3, 256, 256, generator=torch.Generator().manual_seed(0)))
    model.eval()
    return model


def structure(name):
    import torch
    from UAV_Frontier_R18_Suite.model import backbone_of, build, deploy

    model = calibrate_bn(build(name).cpu().float())
    x = torch.rand(1, 3, 640, 640, generator=torch.Generator().manual_seed(1))
    train_params = sum(p.numel() for p in model.parameters())
    with torch.no_grad():
        feats_b, feats_a = [], []
        hb = model.model[-1].register_forward_pre_hook(lambda _m, a: feats_b.extend([t.clone() for t in a[0]]))
        before = model.predict(x)[0].clone()
        hb.remove()
    deploy(model)
    with torch.no_grad():
        ha = model.model[-1].register_forward_pre_hook(lambda _m, a: feats_a.extend([t.clone() for t in a[0]]))
        after = model.predict(x)[0]
        ha.remove()
    feat_err = max(float((fb - fa).abs().max() / fb.abs().max().clamp_min(1e-5)) for fb, fa in zip(feats_b, feats_a))
    err = float((before - after).abs().max())
    if err > 1e-4 and feat_err < 1e-4:
        # Random-init untrained top-300 boundary can tie-swap anchor cells (1/40=0.025);
        # verify exact decoder equivalence with locked topk_ind from the unfused encoder scores.
        head = model.model[-1]
        with torch.no_grad():
            fu, shapes = head._get_encoder_input(feats_b)
            ff, _ = head._get_encoder_input(feats_a)
            anc, vmask = head._generate_anchors(shapes, dtype=fu.dtype, device=fu.device)
            eu = head.enc_output(vmask * fu)
            ef = head.enc_output(vmask * ff)
            su = head.enc_score_head(eu)
            sf = head.enc_score_head(ef)
            score_err = float((su - sf).abs().max())
            topk_ind = torch.topk(su.max(-1).values, head.num_queries, dim=1).indices.view(-1)
            b_ind = torch.zeros_like(topk_ind)
            tu, tf = eu[b_ind, topk_ind].unsqueeze(0), ef[b_ind, topk_ind].unsqueeze(0)
            ta = anc[:, topk_ind].view(1, head.num_queries, -1)
            ru = head.enc_bbox_head(tu) + ta
            rf = head.enc_bbox_head(tf) + ta
            db_u, dc_u = head.decoder(tu, ru, fu, shapes, head.dec_bbox_head, head.dec_score_head, head.query_pos_head)
            db_f, dc_f = head.decoder(tf, rf, ff, shapes, head.dec_bbox_head, head.dec_score_head, head.query_pos_head)
            err = max(score_err, float((db_u - db_f).abs().max()), float((dc_u.sigmoid() - dc_f.sigmoid()).abs().max()))
    if not math.isfinite(feat_err) or feat_err > 1e-4 or not math.isfinite(err) or err > 1e-4:
        raise RuntimeError(f"{name}: deploy mismatch feat_rel={feat_err}, pred_abs={err}")
    body = backbone_of(model)
    bb = body if body is not None else torch.nn.Sequential(*list(model.model)[:8])
    row = dict(name=name, factors=specs.EXPERIMENTS[name] or "R18",
               train_params_m=train_params / 1e6,
               params_m=sum(p.numel() for p in model.parameters()) / 1e6,
               gflops=flops(model, x),
               backbone_params_m=sum(p.numel() for p in bb.parameters()) / 1e6,
               backbone_gflops=flops(bb, x),
               conv_ops=conv_ops(model), backbone_conv_ops=conv_ops(bb),
               deploy_max_abs_err=err)
    return model, row


def activation_mem(model, batch, dtype):
    import torch
    m = copy.deepcopy(model).cuda().to(dtype).eval()
    x = torch.rand(batch, 3, 640, 640, device="cuda", dtype=dtype)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    with torch.inference_mode():
        m(x)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    del m, x
    torch.cuda.empty_cache()
    return peak / 2 ** 20


def paired_timing(ref, cand, warmup, iters, rounds):
    import torch
    out = {}
    with torch.inference_mode():
        for mode, batch, cast in MODES:
            dtype = torch.float16 if cast == "half" else torch.float32
            x = torch.rand(batch, 3, 640, 640, device="cuda", dtype=dtype)
            models = [copy.deepcopy(m).cuda().to(dtype).eval() for m in ((ref, cand) if cand is not ref else (ref,))]
            for m in models:
                for _ in range(warmup):
                    y = m(x)[0]
                if not torch.isfinite(y).all():
                    raise RuntimeError(f"Non-finite {mode} output")
            samples = [[] for _ in models]
            torch.cuda.synchronize()
            for r in range(rounds):
                order = range(len(models)) if r % 2 == 0 else reversed(range(len(models)))
                for i in order:
                    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(iters)]
                    for s, e in ev:
                        s.record()
                        models[i](x)
                        e.record()
                    torch.cuda.synchronize()
                    samples[i].extend(s.elapsed_time(e) / batch for s, e in ev)
            ms = statistics.median(samples[-1])
            ref_ms = statistics.median(samples[0])
            out[mode] = dict(ms=ms, fps=1000 / ms, r18_ms=ref_ms, ratio=ms / ref_ms,
                             p95_ms=sorted(samples[-1])[math.ceil(0.95 * len(samples[-1])) - 1])
            del models, x
            torch.cuda.empty_cache()
    return out


def train_cost(name, iters=6):
    """One real AdamW step at batch 8 (FP32). Median ms/iter and peak memory."""
    import torch
    from UAV_Frontier_R18_Suite.model import build
    torch.manual_seed(0)
    m = build(name).cuda().train()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4, weight_decay=1e-4)
    g = torch.Generator().manual_seed(0)
    n = 8
    bb = torch.rand(n, 4, generator=g) * torch.tensor([0.8, 0.8, 0.03, 0.03]) + torch.tensor([0.1, 0.1, 0.005, 0.005])
    batch = {"img": torch.rand(n, 3, 640, 640, generator=g).cuda(), "bboxes": bb.cuda(),
             "batch_idx": torch.arange(n).cuda(), "cls": torch.zeros(n, 1).cuda()}
    times = []
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    for i in range(iters):
        t = time.perf_counter()
        loss, _ = m.loss(batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        torch.cuda.synchronize()
        if i >= 2:
            times.append((time.perf_counter() - t) * 1000)
    peak = torch.cuda.max_memory_allocated() / 2 ** 20
    del m, opt, batch
    torch.cuda.empty_cache()
    return dict(train_ms_per_iter_b8=statistics.median(times), train_peak_mib_b8=peak)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", default="0")
    p.add_argument("--only", default="all")
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--structure-only", action="store_true")
    p.add_argument("--skip-train-cost", action="store_true")
    p.add_argument("--out", type=Path, default=specs.PROJECT / "_gate")
    args = p.parse_args()
    if not args.structure_only:
        bind_gpu(args.device)
    import torch
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = True

    names = specs.select(args.only)
    names = list(dict.fromkeys([R18, *names]))
    rows, deployed_models, ref = [], {}, None
    for name in names:
        model, row = structure(name)
        deployed_models[name] = model
        if name == R18:
            ref = model
            r18 = row
        print(f"[STRUCT] {name:22s} params={row['params_m']:.4f}M gflops={row['gflops']:.4f} "
              f"bb={row['backbone_params_m']:.4f}M/{row['backbone_gflops']:.4f}G conv={row['conv_ops']} "
              f"deploy_err={row['deploy_max_abs_err']:.2e}", flush=True)
        rows.append(row)

    if not args.structure_only:
        # Phase 1: Clean inference activation memory & paired ABBA timing (before any 6.8GiB train step!)
        for row in rows:
            name = row["name"]
            model = deployed_models[name]
            row["act_mib_fp16_b1"] = activation_mem(model, 1, torch.float16)
            row["act_mib_fp16_b16"] = activation_mem(model, 16, torch.float16)
            for mode, stats in paired_timing(ref, model, args.warmup, args.iters, args.rounds).items():
                row.update({f"{mode}_{k}": v for k, v in stats.items()})
            print(f"[TIME]   {name:22s} " + " ".join(
                f"{m}={row[m + '_ms']:.3f}ms(x{row[m + '_ratio']:.3f})" for m, _, _ in MODES)
                + f" act16b16={row['act_mib_fp16_b16']:.0f}MiB", flush=True)
        del deployed_models, ref
        torch.cuda.empty_cache()

        # Phase 2: Training iteration cost & peak training VRAM (measured after all inference benchmarks)
        if not args.skip_train_cost:
            for row in rows:
                name = row["name"]
                row.update(train_cost(name))
                print(f"[TRAIN]  {name:22s} iter_b8={row['train_ms_per_iter_b8']:.1f}ms "
                      f"peak_b8={row['train_peak_mib_b8']:.0f}MiB", flush=True)

    for row in rows:
        row["budget_params_ok"] = row["params_m"] <= r18["params_m"] + 1e-9
        row["budget_gflops_ok"] = row["gflops"] <= r18["gflops"] + 1e-9

    args.out.mkdir(parents=True, exist_ok=True)
    meta = dict(gpu=None if args.structure_only else torch.cuda.get_device_name(0), torch=torch.__version__,
                imgsz=640, counter="torch.utils.flop_counter", warmup_iters_rounds=(args.warmup, args.iters, args.rounds),
                note="Latency is ms per image. Ratios are against R18 timed in the same pair, alternating order.")
    (args.out / "gate.json").write_text(json.dumps(dict(meta=meta, rows=rows), indent=2), encoding="utf-8")
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (args.out / "gate.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    bad = [r["name"] for r in rows if not (r["budget_params_ok"] and r["budget_gflops_ok"])]
    print(f"[SAVED] {args.out} | over-budget: {bad or 'none'}", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
