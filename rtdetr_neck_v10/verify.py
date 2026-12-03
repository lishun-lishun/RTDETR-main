"""Check paired initialization, training masks, PAN gradients, fusion and checkpoint reload."""

import argparse
from copy import deepcopy
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rtdetr_neck_v5.verify import BASELINES, build, check_backward, check_forward, check_fusion, log, profile_model
from rtdetr_neck_v6.neck_yz import CoarseDropConcat
from rtdetr_neck_v6.verify import check_checkpoint
from rtdetr_neck_v7.neck_n2_cdc_rep import CDCRepC3
from rtdetr_neck_innovations.verify_repedge_pan import make_batch
from rtdetr_neck_v10 import (
    CoarseDropGain, ConditionalPANDown, GroupedCoarseDropConcat, LowPassDropUpsample, MaskedUpsampleConcat,
)
from RTDETR_Final_Paper_Suite.train_final_suite import MODEL_SPECS
from ultralytics.nn.modules import Conv, RepC3
from ultralytics.utils.torch_utils import ModelEMA, init_seeds
import torch
from torch.nn import functional as F


VARIANTS = {
    "n13": "N13_TopDownCDCPathDrop",
    "n14": "N14_GroupCoarseDrop",
    "n15": "N15_ConditionalPANGradient",
    "n16": "N16_LowPassCoarseDrop",
    "n13-only": "N13_TopDownCDCOnly",
    "n15-fixed": "N15_FixedPANGradient",
}


def check_masks():
    coarse = torch.randn(64, 8, 5, 7)
    lateral = torch.randn_like(coarse)
    group_drop = GroupedCoarseDropConcat()
    torch.manual_seed(27)
    gains = torch.empty(64, 4, 1, 1).bernoulli_(0.85).div_(0.85)
    assert (gains[:, 0] != gains[:, 1]).any()
    torch.manual_seed(27)
    result = group_drop([coarse, lateral])
    expected = torch.cat((coarse * gains.repeat_interleave(2, dim=1), lateral), dim=1)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    torch.testing.assert_close(group_drop.eval()([coarse, lateral]), torch.cat((coarse, lateral), 1))

    smooth_drop = LowPassDropUpsample()
    torch.manual_seed(71)
    gain = torch.empty(64, 1, 1, 1).bernoulli_(0.85).div_(0.85)
    assert (gain == 0).any() and (gain != 0).any()
    smooth = F.avg_pool2d(coarse, 3, stride=1, padding=1, count_include_pad=False)
    torch.manual_seed(71)
    native_up = torch.nn.Upsample(scale_factor=2, mode="nearest")
    torch.testing.assert_close(smooth_drop(coarse), native_up((coarse - smooth) + gain * smooth))
    torch.testing.assert_close(smooth_drop.eval()(coarse), native_up(coarse), rtol=0, atol=0)

    torch.manual_seed(71)
    shared_gain = CoarseDropGain()(coarse)
    torch.testing.assert_close(shared_gain, gain)
    fine = native_up(lateral)
    actual = MaskedUpsampleConcat()([coarse, fine, shared_gain])
    torch.manual_seed(71)
    reference_y = CoarseDropConcat()([native_up(coarse), fine])
    torch.testing.assert_close(actual, reference_y, rtol=0, atol=0)


def check_pan_gradient(dropped, kept):
    # Both kinds of samples share a BN batch. The multiplier belongs after the
    # native input VJP and must never scale the weight gradient or the direct F3 path.
    down = ConditionalPANDown(4, 6, dropped, kept)
    native = Conv(4, 6, 3, 2)
    native.load_state_dict(down.state_dict(), strict=True)
    x = torch.randn(4, 4, 8, 10, requires_grad=True)
    ref = x.detach().clone().requires_grad_()
    gain = x.new_tensor([0, 1 / 0.85, 1 / 0.85, 0]).view(4, 1, 1, 1)
    actual, expected = down([x, gain]), native(ref)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    upstream = torch.randn_like(actual)
    direct = torch.randn_like(x)
    dx, *dw = torch.autograd.grad((actual * upstream).sum() + (x * direct).sum(), (x, *down.parameters()))
    ref_dx, *ref_dw = torch.autograd.grad((expected * upstream).sum(), (ref, *native.parameters()))
    scale = x.new_tensor([dropped, kept, kept, dropped]).view(4, 1, 1, 1)
    torch.testing.assert_close(dx, ref_dx * scale + direct)
    for a, b in zip(dw, ref_dw):
        torch.testing.assert_close(a, b)


def check_wiring(parent, candidate, variant):
    assert candidate.yaml["backbone"] == parent.yaml["backbone"]
    assert candidate.yaml["head"][-1] == parent.yaml["head"][-1]
    p4, p3, _, _ = [m.i for m in parent.model if type(m) is RepC3]
    route = {p3 - 3: CoarseDropGain, p3 - 1: MaskedUpsampleConcat, p3 + 1: ConditionalPANDown}
    replacements = {
        "n13": {p4: CDCRepC3, p3: CDCRepC3, p3 - 1: CoarseDropConcat},
        "n13-only": {p4: CDCRepC3, p3: CDCRepC3},
        "n14": {p3 - 1: GroupedCoarseDropConcat},
        "n15": route,
        "n15-fixed": route,
        "n16": {p3 - 3: LowPassDropUpsample},
    }[variant]
    sources = {}
    if variant in ("n15", "n15-fixed"):
        sources = {p3 - 1: [p3 - 4, -1, p3 - 3], p3 + 1: [-1, p3 - 3]}
        down = candidate.model[p3 + 1]
        expected = (0.5, 1.0) if variant == "n15" else (0.925, 0.925)
        assert (down.dropped_scale, down.kept_scale) == expected
    assert len(candidate.model) == len(parent.model)
    for i, (original, new) in enumerate(zip(parent.model, candidate.model)):
        assert type(new) is replacements.get(i, type(original)), (i, type(new))
        assert new.f == sources.get(i, original.f), (i, new.f)
    new_state = candidate.state_dict()
    for name, value in parent.state_dict().items():
        torch.testing.assert_close(new_state[name], value, rtol=0, atol=0, msg=name)


def check_cdc_updates(model, device):
    """The zero-initialized BN must open before the CDC kernel can learn on the next step."""
    model.to(device).train()
    blocks = [block for stage in model.model if isinstance(stage, CDCRepC3) for block in stage.m]
    assert blocks
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    use_amp = device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp, init_scale=1.0)
    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        batch = make_batch(size=192)
        with torch.autocast(device.type, enabled=use_amp):
            loss, _ = model(batch)
        assert torch.isfinite(loss).all()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        for block in blocks:
            grad = block.cdc_bn.weight.grad if step == 0 else block.cdc_weight.grad
            assert grad is not None and torch.isfinite(grad).all() and grad.abs().max() > 0
        scaler.step(optimizer)
        scaler.update()
    optimizer.zero_grad(set_to_none=True)


def verify(parent, parent_profile, cfg, variant, device):
    torch.manual_seed(7)
    model = build(cfg).eval()
    check_wiring(parent, model, variant)
    with torch.no_grad():
        x = torch.rand(1, 3, 192, 192)
        torch.testing.assert_close(model(x)[0], parent(x)[0], rtol=0, atol=0)
    check_forward(model, device)
    model.cpu()
    error = check_fusion(model, len(model.yaml["backbone"]))
    deployed = deepcopy(model).eval().fuse(verbose=False)
    check_forward(deployed, device)
    profile = profile_model(deployed.cpu())
    assert profile == parent_profile, (profile, parent_profile)
    del deployed
    ema = ModelEMA(model)
    check_backward(model, torch.device("cpu"))
    if device.type == "cuda":
        check_backward(model, device)
    if variant in ("n13", "n13-only"):
        check_cdc_updates(model, device)
    model.cpu()
    ema.update(model)
    check_checkpoint(model, ema)
    log("verified", name=cfg.stem, fp64_fusion_error=error, fp32_backward=True,
        amp_backward=device.type == "cuda", ema_reload=True, **profile)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", choices=BASELINES)
    parser.add_argument("--variant", choices=VARIANTS)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() and not args.cpu else "cpu")
    init_seeds(7, deterministic=True)
    check_masks()
    check_pan_gradient(0.5, 1.0)
    check_pan_gradient(0.925, 0.925)
    log("mask_and_gradient_checks_passed", device=str(device))
    for backbone, cfg in BASELINES.items():
        if args.backbone and args.backbone != backbone:
            continue
        torch.manual_seed(7)
        parent = build(cfg).eval()
        parent_profile = profile_model(deepcopy(parent).fuse(verbose=False))
        prefix = "R18" if backbone == "r18" else "Imp1"
        for variant, suffix in VARIANTS.items():
            if args.variant and args.variant != variant:
                continue
            yaml_path, extra_loss = MODEL_SPECS[f"{prefix}_Neck{suffix}"]
            assert not extra_loss
            verify(parent, parent_profile, yaml_path, variant, device)


if __name__ == "__main__":
    main()
