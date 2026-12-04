"""Convert compatible fused top-down RepC3 layers without retraining."""

import argparse
from pathlib import Path
import os
import tempfile

import torch
from torch import nn

from rtdetr_neck_v12.fusion import BoundedRepC3, ProjectedRepC3
from rtdetr_neck_v6.neck_yz import CoarseDropConcat
from ultralytics.nn.modules import CDCRepC3, Concat, Conv, RepC3
from ultralytics.nn.tasks import attempt_load_one_weight


def pointwise(weight, bias=None):
    out_channels, in_channels = weight.shape
    layer = nn.Conv2d(in_channels, out_channels, 1, bias=bias is not None).to(weight)
    layer.weight.copy_(weight[:, :, None, None])
    if bias is not None:
        layer.bias.copy_(bias)
    return layer.requires_grad_(False)


def projections(lateral, block):
    if isinstance(block, BoundedRepC3):
        weight, bias = block.packed.weight, block.packed.bias
    else:
        if not all(isinstance(op.act, nn.SiLU) for op in (block.cv1, block.cv2)):
            raise ValueError("Expected two SiLU projections")
        weight = torch.cat((block.cv1.conv.weight, block.cv2.conv.weight))
        bias = torch.cat((block.cv1.conv.bias, block.cv2.conv.bias))
    # W[U(C), A*L+b]+d = U(Wc*C) + (Wl*A)*L + Wl*b+d.
    wc, wl = weight.flatten(1).chunk(2, dim=1)
    return pointwise(wc), pointwise(wl @ lateral.weight.flatten(1), wl @ lateral.bias + bias)


@torch.no_grad()
def convert(model):
    """Replace only native, single-consumer nearest / lateral / concat / RepC3 runs."""
    layers = model.model
    consumers = [[] for _ in layers]
    for i, layer in enumerate(layers):
        for source in ([layer.f] if isinstance(layer.f, int) else layer.f):
            index = source if source >= 0 else i + source
            if index >= 0:
                consumers[index].append(i)

    changed = []
    for i in range(len(layers) - 3):
        up, lateral, merge, block = layers[i:i + 4]
        if not (isinstance(up, nn.Upsample) and up.mode == "nearest"
                and type(lateral) is Conv and isinstance(lateral.act, nn.Identity)
                and type(merge) in (Concat, CoarseDropConcat)
                and type(block) in (RepC3, CDCRepC3, BoundedRepC3)):
            continue
        if (consumers[i:i + 3] != [[i + 2], [i + 2], [i + 3]] or block.f != -1
                or list(merge.f) not in ([-2, -1], [i, i + 1])
                or getattr(merge, "d", getattr(merge, "dim", None)) != 1):
            continue
        if lateral.conv.kernel_size != (1, 1) or lateral.conv.groups != 1 or lateral.conv.stride != (1, 1):
            continue
        low, high = projections(lateral.conv, block)
        # Keep graph indices and save references intact. Identity passes the
        # two tensors straight through instead of concatenating at full size.
        replacements = (low, high, nn.Identity(), ProjectedRepC3(up, block))
        for j, op in enumerate(replacements, start=i):
            op.i, op.f = j, layers[j].f
            op.type = type(op).__name__
            op.np = sum(p.numel() for p in op.parameters())
            layers[j] = op.eval()
        changed.append(i + 3)
    if not changed:
        raise ValueError("No compatible nearest-neighbor top-down RepC3 found")
    return changed


@torch.no_grad()
def features(model, image):
    values = []

    def capture(_, args):
        values.extend(args[0])

    handle = model.model[-1].register_forward_pre_hook(capture)
    try:
        model(image)
    finally:
        handle.remove()
    if len(values) != 3:
        raise ValueError("Expected three RT-DETR decoder inputs")
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.weights.is_file():
        parser.error(f"Missing checkpoint: {args.weights}")
    output = args.output or args.weights.with_name(args.weights.stem + "_n24.pt")
    if output.suffix != ".pt" or output.exists():
        parser.error(f"Choose a new .pt output: {output}")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    model, _ = attempt_load_one_weight(str(args.weights), device="cpu")
    model.eval().fuse(verbose=False)
    image = torch.rand(1, 3, 192, 256, generator=torch.Generator().manual_seed(7))
    before = features(model, image)
    changed = convert(model)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        candidate = Path(tmp) / "converted.pt"
        torch.save({"model": model, "train_args": model.args, "epoch": -1}, candidate)
        loaded, _ = attempt_load_one_weight(str(candidate), device="cpu")
        after = features(loaded.eval().fuse(verbose=False), image)
        for expected, actual in zip(before, after):
            torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-4)
        # Publish only a validated file, without replacing a concurrent output.
        if os.name == "nt":
            candidate.rename(output)  # Windows rename fails when the target exists.
        else:
            os.link(candidate, output)
    error = max((x - y).abs().max().item() for x, y in zip(before, after))
    print(f"N24 layers={changed} FP32 max feature error={error:.3g} output={output}")


if __name__ == "__main__":
    main()
