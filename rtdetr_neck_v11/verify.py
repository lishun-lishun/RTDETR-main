"""Check CSCR algebra, pyramid paths, paired initialization and end-to-end RT-DETR training."""

import argparse
from copy import deepcopy
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rtdetr_neck_v5.verify import (
    BASELINES, build, check_backward, check_forward, check_fusion, load_yaml_nopre,
    log, measure_pair, profile_model,
)
from rtdetr_neck_v6.verify import check_checkpoint
from rtdetr_neck_v11 import CSCRRepC3
from rtdetr_neck_v11.paired_init import build_paired_pyramid
from RTDETR_Final_Paper_Suite.train_final_suite import MODEL_SPECS
from ultralytics.utils.torch_utils import ModelEMA
import torch
from torch.nn import functional as F


VARIANTS = {
    "n17": "N17_CSCR",
    "n17-control": "N17_SymmetricTie",
    "n18": "N18_TriHub",
    "n19": "N19_ParallelPyramid",
    "n20": "N20_FineFirst",
}


def check_projection(pairing):
    block = CSCRRepC3(16, 12, n=1, pairing=pairing).double().eval()
    x = torch.randn(2, 16, 7, 11, dtype=torch.float64, requires_grad=True)
    weight = block.cv1.conv.weight
    coarse, lateral = x.chunk(2, 1)
    neg_b, a = weight.chunk(2, 1)
    b = -neg_b
    real = F.conv2d(lateral, a) - F.conv2d(coarse, b)
    sign = 1 if pairing == "complex" else -1
    other = F.conv2d(coarse, a) + sign * F.conv2d(lateral, b)
    # Evaluate the actual pre-BN projections under a quarter turn (complex)
    # or a swap (symmetric), with the model's [coarse, lateral] input order.
    transformed = torch.cat((lateral, -sign * coarse), dim=1)
    torch.testing.assert_close(block.cv1.conv(transformed), -sign * other)
    torch.testing.assert_close(F.conv2d(transformed, block.paired_weight()), real)
    real = block.cv1.act(block.cv1.bn(real))
    expected = block.cv3(block.m(real) + block.pair_act(block.pair_bn(other)))
    actual = block(x)
    torch.testing.assert_close(actual, expected)
    upstream = torch.randn_like(actual)
    gradients = torch.autograd.grad(actual, (x, weight), upstream)
    reference = torch.autograd.grad(expected, (x, weight), upstream)
    for grad, ref in zip(gradients, reference):
        torch.testing.assert_close(grad, ref)
        assert all(part.abs().max() > 0 for part in grad.chunk(2, 1))
    block.switch_to_deploy().switch_to_deploy()
    torch.testing.assert_close(block(x), actual)


def check_paths(model, variant):
    # Work with head-relative indices on both backbones. Track ancestors of each
    # decoder input to catch a correctly shaped but accidentally re-routed branch.
    nodes = model.model
    ancestors = []
    for layer in nodes:
        refs = [layer.f] if isinstance(layer.f, int) else layer.f
        parents = {i if i >= 0 else layer.i + i for i in refs} if layer.i else set()
        ancestors.append(parents.union(*(ancestors[i] for i in parents)))
    f3, f4, f5 = nodes[-1].f
    if variant.startswith("n17"):
        assert isinstance(nodes[f3], CSCRRepC3)
        assert nodes[f3].pairing == ("complex" if variant == "n17" else "symmetric")
        assert f3 in ancestors[f4] and f4 in ancestors[f5]
    elif variant == "n18":
        assert f4 in ancestors[f3] and f4 in ancestors[f5]
        assert len(nodes[f4 - 1].f) == 3
    elif variant == "n19":
        top, bottom = nodes[f4 - 1].f
        assert top in ancestors[f3] and bottom not in ancestors[f3]
        assert bottom in ancestors[f5] and top not in ancestors[f5]
    elif variant == "n20":
        assert f5 in ancestors[f4] and f4 in ancestors[f3]
        assert type(nodes[f5 - 1]).__name__ == "AIFI"
        assert len(model.yaml["backbone"]) + 2 in ancestors[f5 - 1]


def verify(path, parent, variant, device):
    cfg = load_yaml_nopre(path, nc=1)
    assert cfg["backbone"] == parent.yaml["backbone"]
    assert cfg["head"][-1][1:] == parent.yaml["head"][-1][1:]
    torch.manual_seed(7)
    model = build_paired_pyramid(cfg, nc=1) if "paired_head" in cfg else build(path)
    start = len(cfg["backbone"])
    torch.testing.assert_close(model.model[:start].state_dict(), parent.model[:start].state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(model.model[-1].state_dict(), parent.model[-1].state_dict(), rtol=0, atol=0)
    for target, source in cfg.get("paired_head", {}).items():
        torch.testing.assert_close(model.model[start + target].state_dict(),
                                   parent.model[start + source].state_dict(), rtol=0, atol=0)
    check_paths(model, variant)
    check_forward(model, device)
    model.cpu()
    error = check_fusion(model, start)
    deployed = deepcopy(model).eval().fuse(verbose=False)
    check_forward(deployed, device)
    deployed.cpu()
    if variant.startswith("n17"):
        layer = deployed.model[deployed.model[-1].f[0]]
        assert hasattr(layer, "cv2") and not hasattr(layer, "pair_bn")
        assert not hasattr(layer.cv1, "bn") and not hasattr(layer.cv2, "bn")
    ema = ModelEMA(model)
    check_backward(model, torch.device("cpu"))
    if device.type == "cuda":
        check_backward(model, device)
    model.cpu()
    ema.update(model)
    check_checkpoint(model, ema)
    profile = profile_model(deployed)
    log("verified", name=path.stem, fp64_max_error=error, amp=device.type == "cuda",
        train_params=sum(p.numel() for p in model.parameters()), **profile)
    return deployed, profile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=VARIANTS)
    parser.add_argument("--backbone", choices=BASELINES)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--bench-warmup", type=int, default=15)
    parser.add_argument("--bench-iters", type=int, default=30)
    parser.add_argument("--bench-rounds", type=int, default=4)
    args = parser.parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() and not args.cpu else "cpu")
    if args.bench and device.type != "cuda":
        parser.error("--bench requires CUDA")
    if min(args.bench_warmup, args.bench_iters, args.bench_rounds) < 1:
        parser.error("benchmark counts must be positive")
    for pairing in ("complex", "symmetric"):
        check_projection(pairing)
    log("projection_checks_passed", device=str(device), torch=torch.__version__)
    for backbone, native in BASELINES.items():
        if args.backbone and args.backbone != backbone:
            continue
        torch.manual_seed(7)
        parent = build(native).eval()
        baseline = deepcopy(parent).fuse(verbose=False)
        base_profile = profile_model(baseline)
        log("parent", name=backbone, **base_profile)
        prefix = "R18" if backbone == "r18" else "Imp1"
        for variant, suffix in VARIANTS.items():
            if args.variant and args.variant != variant:
                continue
            name = f"{prefix}_Neck{suffix}"
            path, extra_loss = MODEL_SPECS[name]
            assert not extra_loss
            deployed, profile = verify(path, parent, variant, device)
            if variant in ("n17", "n17-control", "n20"):
                assert profile == base_profile
            if variant.startswith("n17"):
                # A standard fused RT-DETR can consume these weights with no custom layer.
                native_graph = deepcopy(baseline)
                native_graph.load_state_dict(deployed.state_dict(), strict=True)
                with torch.no_grad():
                    rectangular = torch.rand(1, 3, 192, 256)
                    torch.testing.assert_close(native_graph(rectangular)[0], deployed(rectangular)[0], rtol=0, atol=0)
                del native_graph
                log("native_deploy_roundtrip", name=name, shape=[192, 256], max_abs_error=0)
            if args.bench:
                log("diagnostic", name=name, **measure_pair(baseline, deployed, device, args))


if __name__ == "__main__":
    main()
