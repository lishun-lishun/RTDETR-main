"""Read-only gradient diagnostics on a fixed, unaugmented train batch. No optimizer step."""

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from UAV_Geometry_8Backbones_Suite.runtime import bind_gpu, cuda_fp32, dataset_config


def fixed_batch(data, count, size, device):
    import cv2
    import torch

    config = dataset_config(data.stem, data, required=("train",))
    images = Path(config["train"])
    labels = images.parent.parent / "labels" / images.name
    if not images.is_dir() or config["nc"] != 1:
        raise ValueError("Expected a single-class YOLO images/train directory")
    xs, boxes, ids, names = [], [], [], []
    for path in sorted(images.iterdir()):
        label = labels / (path.stem + ".txt")
        if path.suffix.lower() not in {".jpg", ".png", ".jpeg", ".bmp", ".webp"} or not label.is_file():
            continue
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(path)
        for line in label.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            cls, *box = map(float, line.split())
            if cls != 0 or len(box) != 4:
                raise ValueError(label)
            boxes.append(box)
            ids.append(len(xs))
        rgb = cv2.cvtColor(cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
        xs.append(torch.from_numpy(rgb).permute(2, 0, 1))
        names.append(path.name)
        if len(xs) == count:
            break
    if len(xs) != count:
        raise ValueError("Not enough labeled training images")
    batch = dict(
        img=torch.stack(xs).contiguous().float() / 255.0,
        bboxes=torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
        batch_idx=torch.tensor(ids, dtype=torch.long),
        cls=torch.zeros(len(ids), 1),
    )
    digest = hashlib.sha256()
    for t in batch.values():
        digest.update(t.numpy().tobytes())
    return {k: v.to(device) for k, v in batch.items()}, names, digest.hexdigest()


def inner(a, b):
    # Dot products use small per-parameter reductions, without concatenating model-sized vectors.
    return sum(
        float((u.detach().float() * v.detach().float()).sum())
        for u, v in zip(a, b)
        if u is not None and v is not None
    )


def vector_stats(groups):
    norms = {name: math.sqrt(inner(g, g)) for name, g in groups.items()}
    pairs = {}
    for i, (a, u) in enumerate(groups.items()):
        for b, v in list(groups.items())[i + 1 :]:
            denom = norms[a] * norms[b]
            pairs[a + "__" + b] = max(-1.0, min(1.0, inner(u, v) / denom)) if denom else None
    return dict(
        norm=norms,
        cosine=pairs,
        ratio_to_native={
            name: n / norms["native"] if norms["native"] else None
            for name, n in norms.items()
            if name != "native"
        },
    )


def branches(tap):
    import torch

    with torch.no_grad():
        u, v = [(tap.alpha * tap.out(r)).double().flatten() for r in tap.cache[1:3]]
        aa, ab, bb = float(u @ u), float(u @ v), float(v @ v)
        high = 0.5 * (aa + bb + math.hypot(aa - bb, 2 * ab))
        low = (aa * bb - ab * ab) / high if high else 0.0
        return dict(
            near_norm=math.sqrt(aa),
            far_norm=math.sqrt(bb),
            cosine=ab / math.sqrt(aa * bb) if aa * bb else None,
            condition_number=math.sqrt(high / low) if low > 0 else None,
        )


def analyze(model, batch, epoch):
    """Use a private model instance in a standalone process, with BN and RNG isolated from training."""
    import torch

    from SURE_HNP_Suite.modules.sure_core import SureHNP, auxiliary_loss

    taps = [m for m in model.modules() if isinstance(m, SureHNP)]
    if len(taps) != 1 or not taps[0].use_utility or taps[0].probe is None:
        raise ValueError("Expected E6/E7/E10/E11/E12/E13 with an intact probe")
    tap = taps[0]
    model.float().train().requires_grad_(True)
    # Capture just the unmodified native objective; compute the identical auxiliary terms once below.
    config = model.yaml.pop("sure_hnp")
    tap.capture = True
    tap.epoch = epoch - 1
    try:
        native, _ = model(dict(batch, epoch=epoch - 1))
        extra, metrics, terms = auxiliary_loss(tap, batch, config, return_terms=True)
        details = branches(tap)
        groups = {
            k: list(getattr(tap, k).parameters())
            for k in ("route_head", "descriptor", "near", "far", "probe", "scale_head", "project", "out")
            if hasattr(tap, k)
        }
        params = list(model.parameters())
        indices = {id(p): i for i, p in enumerate(params)}
        grads = {}
        losses = dict(native=native, **terms)
        for label, term in losses.items():
            grads[label] = (
                torch.autograd.grad(term, params, allow_unused=True, retain_graph=True)
                if term.requires_grad
                else (None,) * len(params)
            )
        grads["auxiliary"] = tuple(
            sum((x for x in g if x is not None), start=0) if any(x is not None for x in g) else None
            for g in zip(grads["probe"], grads["scale"], grads["utility"])
        )
        result = {"whole_model": vector_stats(grads)}
        for k, group in groups.items():
            result[k] = vector_stats({name: [g[indices[id(p)]] for p in group] for name, g in grads.items()})
        for key in ("probe", "near", "far", "out"):
            if result[key]["norm"]["utility"] != 0:
                raise AssertionError(f"Utility target gradient leaked into {key}")
        if any(p.grad is not None for p in params):
            raise AssertionError("Unexpected parameter .grad")
        return dict(
            simulated_epoch=epoch,
            losses={k: float(v.detach()) for k, v in dict(losses, auxiliary=extra).items()},
            gradients=result,
            branches=details,
            metrics=metrics,
            mode=tap.mode,
            confidence_policy=config.get("mug_confidence", "shared"),
        )
    finally:
        tap.cache = None
        tap.capture = False
        model.yaml["sure_hnp"] = config


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exp", default="E6,E7,E10,E11,E12,E13", help="Fresh paired scratch models")
    p.add_argument(
        "--weights", nargs="+", type=Path, help="Instead use trusted, unstripped checkpoints, one per trial"
    )
    p.add_argument("--data", type=Path, default=ROOT / "dataset/DUT-Anti-UAV.yaml")
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--size", type=int, choices=(128, 640), default=640)
    p.add_argument(
        "--epoch", type=int, default=20, help="One-based schedule position for the diagnostic only"
    )
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    if min(args.batch, args.epoch) < 1 or args.out.exists():
        p.error("Use a new output and positive batch, epoch")
    if args.device != "cpu":
        bind_gpu(args.device)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".yolo"))
    import torch

    from SURE_HNP_Suite.training import config_path, paired_model
    from ultralytics.nn.tasks import attempt_load_one_weight

    if args.device != "cpu":
        cuda_fp32()
    device = torch.device("cpu" if args.device == "cpu" else "cuda:0")
    batch, names, sha = fixed_batch(args.data, args.batch, args.size, device)
    result = dict(
        split="train", images=names, batch_sha256=sha, size=args.size, device=str(device), models=[]
    )
    for item in args.weights or args.exp.split(","):
        with torch.random.fork_rng(devices=[] if device.type == "cpu" else [0]):
            if args.weights:
                if not item.is_file():
                    raise FileNotFoundError(item)
                model, ckpt = attempt_load_one_weight(str(item), device=torch.device("cpu"))
                del ckpt
                source = item.parent.parent.name + "/" + item.name
            else:
                model, _ = paired_model(config_path(item))
                source = "scratch/" + item
            model.to(device)
            torch.manual_seed(0)
            row = analyze(model, batch, args.epoch)
            print(source, row["gradients"]["whole_model"]["ratio_to_native"], flush=True)
            result["models"].append(dict(source=source, **row))
            del model
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
