"""Step-1 Fast Falsification Screen (~10 min per arm): warm fine-tune from a trained OneWarp (or native) R18 checkpoint.

Because `RGC_ODP_Suite.core.attach()` preserves 100% of all 533 native state_dict keys and initializes all residual
scalars (gamma, alpha) to 0, attaching RGC-R18 and/or ODP-CCFM onto an already-converged baseline checkpoint yields
bit-identical predictions at iter=0, bypassing cold-start convergence-speed confounders (T1/T8 trap).

Only `train` and `val` are read; `test` is NEVER touched.
Usage:
  python RGC_ODP_Suite/tools/screen_finetune.py --weights <B_Baseline_s0_onewarp/weights/best_e150.pt> --arm RO --epochs 6 --out screen_RO_s0.json
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

ARM_CFGS = {
    "B": None,
    "R": dict(rgc=True, odp=False),
    "O": dict(rgc=False, odp=True),
    "RO": dict(rgc=True, odp=True),
}


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, required=True, help="Trained native R18 checkpoint (e.g. OneWarp best_e150.pt)")
    p.add_argument("--arm", required=True, choices=tuple(ARM_CFGS), help="B (control), R (+RGC), O (+ODP), RO (+RGC+ODP)")
    p.add_argument("--aug", default="onewarp", choices=("onewarp", "native"))
    p.add_argument("--epochs", type=float, default=6.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lr-base", type=float, default=1e-4)
    p.add_argument("--lr-new", type=float, default=5e-4)
    p.add_argument("--data", type=Path, default=ROOT / "dataset/DUT-Anti-UAV.yaml")
    p.add_argument("--device", default="0")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit-val", type=int, default=0, help="Optional val subset size for quick smoke testing only")
    p.add_argument("--out", type=Path, required=True)
    return p.parse_args()


def main():
    a = arguments()
    from UAV_Geometry_8Backbones_Suite.runtime import bind_gpu, dataset_config
    bind_gpu(a.device)
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"

    import numpy as np
    import torch
    import torch.nn as nn

    from OneWarp_Suite.data import OneWarpDataset
    from PhaseFDR_Suite.tools.evaluate import load_val
    from RGC_ODP_Suite import stats
    from RGC_ODP_Suite.core import attach, gate_summary
    from RGC_ODP_Suite.specs import BASE
    from UAV_Scratch_8_Suite.train_single_exp import recipe
    from ultralytics.cfg import get_cfg
    from ultralytics.models.rtdetr.val import RTDETRDataset
    from ultralytics.nn.tasks import RTDETRDetectionModel

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)

    data = dataset_config(a.data.stem, a.data, required=("train", "val"))
    hyp = get_cfg(overrides=dict(recipe(False), epochs=max(1, int(math.ceil(a.epochs))), seed=a.seed, workers=a.workers, imgsz=640))

    # Build clean native R18, load 100% of baseline checkpoint weights, then attach RGC/ODP in place
    ck = torch.load(a.weights, map_location="cpu", weights_only=False)
    src_model = (ck.get("ema") or ck["model"]).float()
    if getattr(src_model, "rgc_odp_cfg", None) is not None or getattr(src_model, "phase_cfg", None) is not None:
        raise ValueError("Expected an unmodified native R18 baseline checkpoint as warm-start source")

    model = RTDETRDetectionModel(str(BASE), nc=1, verbose=False)
    model.load_state_dict(src_model.state_dict(), strict=True)
    native_param_ids = {id(p) for p in model.parameters()}
    native_bn_ids = {id(m) for m in model.modules() if isinstance(m, nn.BatchNorm2d)}

    cfg = ARM_CFGS[a.arm]
    if cfg is not None:
        attach(model, cfg, seed=a.seed)
    model.args = hyp
    model = model.cuda()

    new_params = [p for p in model.parameters() if id(p) not in native_param_ids]
    base_params = [p for p in model.parameters() if id(p) in native_param_ids]
    for p in model.parameters():
        p.requires_grad_(True)

    groups = [dict(params=base_params, lr=a.lr_base)]
    if new_params:
        groups.append(dict(params=new_params, lr=a.lr_new))
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)

    ds_cls = OneWarpDataset if a.aug == "onewarp" else RTDETRDataset
    ds = ds_cls(img_path=data["train"], imgsz=640, batch_size=8, augment=True, hyp=hyp, rect=False, cache=None, prefix="", data=data)
    dl = torch.utils.data.DataLoader(
        ds,
        batch_size=8,
        shuffle=True,
        num_workers=a.workers,
        drop_last=True,
        collate_fn=ds.collate_fn,
        generator=torch.Generator().manual_seed(a.seed),
        persistent_workers=(a.workers > 0),
    )

    images, gt = load_val(data)
    if a.limit_val > 0:
        images, gt = images[:a.limit_val], gt[:a.limit_val]
    seen_path = ROOT / "DSF_Suite/data/val_nn_train.npy"
    seen = (np.load(seen_path) < 0.05)[:len(images)] if seen_path.is_file() else None

    ema_tensors = {k: v.clone() for k, v in model.state_dict().items() if v.is_floating_point()}

    def set_train_mode():
        model.train()
        # Keep pre-converged native BN running statistics frozen; allow newly attached BN stats to adapt
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d) and id(m) in native_bn_ids:
                m.eval()

    def run_eval(step_num: int) -> dict:
        live = {k: v.clone() for k, v in model.state_dict().items() if v.is_floating_point()}
        sd = model.state_dict()
        for k, v in ema_tensors.items():
            sd[k].copy_(v)
        model.eval()
        boxes, scores = [], []
        with torch.no_grad():
            for i in range(0, len(images), 8):
                x = torch.from_numpy(images[i:i + 8]).cuda().permute(0, 3, 1, 2).float() / 255.0
                y = model(x)[0].double()
                boxes.append(y[..., :4].cpu().numpy())
                scores.append(y[..., 4:].amax(-1).cpu().numpy())
        b_arr, s_arr = np.concatenate(boxes), np.concatenate(scores)
        stats.check_boxes(b_arr, s_arr)
        u = stats.ultra(b_arr, s_arr, gt)
        c = stats.coco(b_arr, s_arr, gt)
        loc = stats.localization(b_arr, s_arr, gt, u["ap75"])
        rep = stats.representation_probe(model, images, gt, batch=8)
        bg = stats.background(b_arr, s_arr, gt, seen) if (seen is not None and len(seen) == len(b_arr)) else None
        gates = gate_summary(model)
        for k, v in live.items():
            sd[k].copy_(v)
        set_train_mode()
        return dict(
            iter=step_num,
            ultra={k: round(v, 3) for k, v in u.items()},
            coco={k: round(v, 3) for k, v in c.items()},
            loc=loc,
            repr=rep,
            background=bg,
            gates=gates,
        )

    log = [run_eval(0)]
    print(f"[SCREEN {a.arm} iter=0] ultra={log[0]['ultra']} M3_rank={log[0]['repr']['M3']['eff_rank']} gates={log[0]['gates']}", flush=True)

    total_iters = max(1, int(round(a.epochs * len(dl))))
    it = 0
    running_loss = 0.0
    t0 = time.time()
    set_train_mode()

    while it < total_iters:
        for batch in dl:
            lr_mult = min(1.0, (it + 1) / 100.0) * (0.5 + 0.5 * math.cos(math.pi * it / total_iters))
            opt.param_groups[0]["lr"] = a.lr_base * lr_mult
            if len(opt.param_groups) > 1:
                opt.param_groups[1]["lr"] = a.lr_new * lr_mult

            batch = {k: v.cuda(non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}
            batch["img"] = batch["img"].float() / 255.0

            loss, _ = model.loss(batch)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.1)
            opt.step()
            opt.zero_grad()

            it += 1
            running_loss += float(loss.item())
            decay = min(0.998, it / (it + 10.0))
            with torch.no_grad():
                sd = model.state_dict()
                for k, v in ema_tensors.items():
                    v.lerp_(sd[k], 1.0 - decay)

            if it % 200 == 0:
                print(f"  [{a.arm}] it {it}/{total_iters} loss={running_loss/200:.3f} {(time.time()-t0)/it:.3f}s/it", flush=True)
                running_loss = 0.0
            if it >= total_iters or it % (2 * len(dl)) == 0:
                ev = run_eval(it)
                log.append(ev)
                print(f"[SCREEN {a.arm} iter={it}] ultra={ev['ultra']} M3_rank={ev['repr']['M3']['eff_rank']} gates={ev['gates']}", flush=True)
            if it >= total_iters:
                break

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(
        json.dumps(
            dict(arm=a.arm, aug=a.aug, weights=str(a.weights), seed=a.seed, epochs=a.epochs, total_iters=total_iters, log=log),
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[SCREEN DONE] saved to {a.out}", flush=True)


if __name__ == "__main__":
    main()
