"""Fused whole-detector check and CUDA timing using the same R18 deployment contract."""

import argparse
import copy
import gc
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from SURE_HNP_Suite.tools.generate import SPECS
from SURE_HNP_Suite.training import config_path, paired_model
from UAV_Geometry_8Backbones_Suite.runtime import bind_gpu, cuda_fp32
from UAV_Geometry_8Backbones_Suite.speed_gate import (
    capture,
    count_flops,
    prediction_error,
    timing_pair,
)


def prepare(name):
    import torch

    from SURE_HNP_Suite.modules.sure_core import SureHNP, strip_aux

    m, sha = paired_model(config_path(name))

    def params():
        return sum(p.numel() for p in m.parameters())

    row = dict(name=name, initial_native_sha256=sha, train_params=params())
    strip_aux(m.eval())
    row.update(stripped_params=params())
    with torch.no_grad():
        # Same temporary BN calibration as UAV_Scratch_8_Suite/speed_gate.py.
        for layer in m.modules():
            if isinstance(layer, torch.nn.BatchNorm2d):
                layer.momentum = 0.5
                layer.train()
        m(torch.rand(2, 3, 256, 256, generator=torch.Generator().manual_seed(0)))
        m.eval()
        x = torch.rand(1, 3, 640, 640, generator=torch.Generator().manual_seed(1))

        def features():
            scores = []
            hook = m.model[-1].enc_score_head.register_forward_hook(lambda mod, inp, out: scores.append(out))
            try:
                pred, levels = capture(m, x)
            finally:
                hook.remove()
            return pred, levels, scores[0]

        pred, levels, scores = features()
        m.fuse(verbose=False)
        fused, levels2, scores2 = features()
        rel = max(float((a - b).abs().max() / a.abs().max().clamp_min(1e-6)) for a, b in zip(levels, levels2))
        diff = float((scores - scores2).abs().max())
        raw = aligned = prediction_error(pred, fused)
        top = scores.flatten().topk(301)
        changed = len(set(top.indices[:300].tolist()) - set(scores2.flatten().topk(300).indices.tolist()))
        if changed:
            if top.values[299] - top.values[300] > 2 * diff:
                raise ValueError("Top-k mismatch larger than numerical error")
            hook = m.model[-1].enc_score_head.register_forward_hook(lambda mod, inp, out: scores)
            try:
                aligned = prediction_error(pred, m(x)[0])
            finally:
                hook.remove()
        if not (diff <= 1e-4 and rel <= 1e-4 and aligned <= 1e-4):
            raise RuntimeError(f"Failed fusion check: {diff}, {rel}, {aligned}")
        gf, counter = count_flops(m, x)
        row.update(
            fused_params=params(),
            gflops=gf,
            counter=counter,
            changed_top300=changed,
            raw_error=raw,
            aligned_error=aligned,
            encoder_logit_error=diff,
            feature_relative_error=rel,
        )
        if isinstance(m.model[6], SureHNP):
            tap = m.model[6]
            ring_dense = 2 * 80**2 * 16 * (25 + 49)
            row["ring_dense_flops"] = ring_dense
            try:
                from thop import profile

                macs, _ = profile(copy.deepcopy(tap.near), inputs=(torch.ones(1, 16, 80, 80),), verbose=False)
                row["thop_near_macs"] = int(macs)
            except ImportError:
                row["thop_near_macs"] = None
        return m, row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="0")
    p.add_argument("--only", default=",".join(e.split("_")[0] for e in SPECS))
    p.add_argument("--structure-only", action="store_true")
    p.add_argument("--warmup", type=int, default=30)
    p.add_argument("--iters", type=int, default=100)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--out", type=Path, default=ROOT / "runs/SURE_HNP/fused.json")
    a = p.parse_args()
    if min(a.warmup, a.iters, a.repeats) < 1:
        p.error("Positive timing counts required")
    if not a.structure_only:
        bind_gpu(a.device)
    import torch

    meta = dict(
        imgsz=640,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        models=[],
        flops="2 per MAC. Pooling, scatter, softmax, normalization, indexing and elementwise operations may be omitted.",
    )
    if not a.structure_only:
        cuda_fp32()
        meta.update(device=torch.cuda.get_device_name(0), warmup=a.warmup, iters=a.iters, repeats=a.repeats)
    a.out.parent.mkdir(exist_ok=True, parents=True)
    ref, base = prepare("E0")
    for name in dict.fromkeys(["E0"] + a.only.split(",")):
        model, row = (ref, base) if name == "E0" else prepare(name)
        if row["initial_native_sha256"] != base["initial_native_sha256"]:
            raise RuntimeError("Different native weights")
        if not a.structure_only:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            row["time"] = timing_pair(ref, model, a.warmup, a.iters, a.repeats)
            row["pair_peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
        print(json.dumps(row), flush=True)
        meta["models"].append(row)
        a.out.write_text(json.dumps(meta, indent=2, allow_nan=False), encoding="utf8")
        del model
        gc.collect()


if __name__ == "__main__":
    main()
