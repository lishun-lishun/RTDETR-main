"""Verify NeckN9-N12 on both backbones (paired init, t=0 identity, FP64 deploy fold, 2-step AMP grad, EMA reload, E0_seed0 parity)."""

import argparse
import copy
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from RTDETR_Final_Paper_Suite.train_final_suite import MODEL_SPECS
from rtdetr_neck_innovations.verify_repedge_pan import forward_pre_decoder, randomize_bns
from rtdetr_neck_v5.verify import BASELINES, build, check_backward, check_forward, log, measure_pair, profile_model
from rtdetr_neck_v6.verify import check_checkpoint, check_coarse_dropout, check_pan_gradient
from rtdetr_neck_v9.dual_cdc import DualBandCDCRepC3, DualBandCDCRepConv
import torch
import yaml
from ultralytics.cfg import DEFAULT_CFG, get_cfg
from ultralytics.utils.torch_utils import ModelEMA

VARIANTS = {
    "n9": "N9_P3DualCDC",
    "n10": "N10_DecoupledP3",
    "n11": "N11_DecoupledCentroid",
    "n12": "N12_DecoupledDualCDC",
}


def check_paired_init_and_eval_identity(parent, candidate):
    """Every native tensor (including Backbone, shared CCFM, and RTDETRDecoder) must match bit-for-bit."""
    assert len(parent.model) == len(candidate.model)
    p_dec = parent.model[-1].state_dict()
    c_dec = candidate.model[-1].state_dict()
    assert p_dec.keys() == c_dec.keys()
    for k in p_dec:
        assert torch.equal(p_dec[k], c_dec[k]), f"Decoder weight mismatch at {k}"

    x = torch.rand(1, 3, 192, 192)
    with torch.no_grad():
        torch.testing.assert_close(candidate.eval()(x)[0], parent.eval()(x)[0], rtol=0, atol=0)


def check_dual_cdc_two_step_grad(model, device):
    """Verify both bands of DualBandCDCRepConv receive finite non-zero gradients across a 2-step AdamW loop."""
    dual_blocks = [b for m in model.model if isinstance(m, DualBandCDCRepC3) for b in m.m if isinstance(b, DualBandCDCRepConv)]
    if not dual_blocks:
        return
    m_copy = copy.deepcopy(model).to(device).train()
    opt = torch.optim.AdamW(m_copy.parameters(), lr=1e-3)
    for step in range(2):
        batch = {
            "img": torch.rand(2, 3, 192, 192, device=device),
            "batch_idx": torch.tensor([0, 1], dtype=torch.long),
            "cls": torch.zeros(2, 1),
            "bboxes": torch.tensor([[0.3, 0.4, 10 / 192, 12 / 192], [0.7, 0.6, 14 / 192, 16 / 192]]),
        }
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device.type, enabled=device.type == "cuda", dtype=torch.float16 if device.type == "cuda" else torch.bfloat16):
            loss, _ = m_copy(batch)
        loss.backward()
        if step == 1:
            for blk in (b for m in m_copy.model if isinstance(m, DualBandCDCRepC3) for b in m.m):
                assert blk.dual_weight.grad is not None and torch.isfinite(blk.dual_weight.grad).all()
                assert blk.dual_weight.grad[: blk.low_c].abs().max() > 0, "low-pass band got zero grad"
                assert blk.dual_weight.grad[blk.low_c :].abs().max() > 0, "high-pass CDC band got zero grad"
                assert blk.cdc_logit.grad is not None and blk.cdc_logit.grad.abs().max() > 0, "cdc_logit got zero grad"
        opt.step()


@torch.no_grad()
def check_v9_fusion(model, backbone_depth):
    m = copy.deepcopy(model).cpu().double().eval()
    randomize_bns(m, backbone_depth)
    # Perturb zero-initialized parameters (`dual_bn.weight`, `shift_xy`) so deploy folding is genuinely stressed!
    for mod in m.model[backbone_depth:-1].modules():
        if isinstance(mod, DualBandCDCRepConv):
            mod.dual_bn.weight.normal_(0.0, 0.25)
            mod.dual_bn.bias.normal_(0.0, 0.1)
            mod.cdc_logit.normal_(0.5, 0.5)
        elif hasattr(mod, "shift_xy"):
            mod.shift_xy.uniform_(-0.4, 0.4)
    x = torch.rand(1, 3, 192, 192, dtype=torch.float64)
    before = forward_pre_decoder(m, x)
    fused = m.fuse(verbose=False)
    after = forward_pre_decoder(fused, x)
    diffs = [float((a - b).abs().max().item()) for a, b in zip(before, after)]
    assert len(diffs) == 3 and all(d < 1e-9 for d in diffs), diffs
    return max(diffs)


def check_cli_e0_parity(key):
    e0 = yaml.safe_load((ROOT / "runs/hrnet_lite_suite/E0_seed0/args.yaml").read_text(encoding="utf-8"))
    ignore = {"model", "data", "project", "name", "save_dir"}
    cmd = [
        sys.executable,
        str(ROOT / "RTDETR_Final_Paper_Suite/train_final_suite.py"),
        "--dataset", "DUT-Anti-UAV",
        "--data", "dataset/DUT-Anti-UAV.yaml",
        "--model", key,
        "--device", "0",
    ]
    out = subprocess.check_output(cmd, cwd=str(ROOT), text=True, encoding="utf-8")
    lines = out.splitlines()
    s = next(i for i, l in enumerate(lines) if l.strip().startswith("{"))
    e = next(i for i in range(s, len(lines)) if lines[i].strip() == "}")
    parsed = json.loads("\n".join(lines[s : e + 1]))
    full_cfg = vars(get_cfg(DEFAULT_CFG, {**parsed, "mode": "train", "task": "detect"}))
    diffs = {k: (e0[k], full_cfg.get(k)) for k in e0 if k not in ignore and e0[k] != full_cfg.get(k)}
    assert not diffs, f"E0_seed0 parity mismatch for {key}: {diffs}"


def verify_one(parent, ref_profile, key, variant, yaml_path, device):
    check_cli_e0_parity(key)
    torch.manual_seed(7)
    model = build(yaml_path).eval()
    check_paired_init_and_eval_identity(parent, model)
    if variant in ("n10", "n11", "n12"):
        check_coarse_dropout(model)
        check_pan_gradient(model)
    check_forward(model, device)
    model.cpu()
    fusion_err = check_v9_fusion(model, len(model.yaml["backbone"]))
    deployed = copy.deepcopy(model).eval().fuse(verbose=False)
    check_forward(deployed, device)
    deployed.cpu()
    prof = profile_model(deployed)
    assert prof["deploy_params"] == ref_profile["deploy_params"], (prof, ref_profile)
    assert abs(prof["gflops_640"] - ref_profile["gflops_640"]) < 1e-3, (prof, ref_profile)

    ema = ModelEMA(model)
    check_backward(model, torch.device("cpu"))
    if device.type == "cuda":
        check_backward(model, device)
        check_dual_cdc_two_step_grad(model, device)
    model.cpu()
    ema.update(model)
    check_checkpoint(model, ema)
    log(
        "structural_pass",
        name=key,
        paired_init=True,
        e0_94key_parity=True,
        fp64_fusion_error=fusion_err,
        fp32_backward=True,
        amp_backward=device.type == "cuda",
        ema_reload=True,
        **prof,
    )
    return deployed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", choices=BASELINES)
    parser.add_argument("--variant", choices=VARIANTS)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--bench-warmup", type=int, default=15)
    parser.add_argument("--bench-iters", type=int, default=30)
    parser.add_argument("--bench-rounds", type=int, default=4)
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() and not args.cpu else "cpu")
    if args.bench and device.type != "cuda":
        parser.error("--bench requires CUDA")

    log(
        "environment",
        torch_version=str(torch.__version__),
        device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    )
    for backbone, base_yaml in BASELINES.items():
        if args.backbone and args.backbone != backbone:
            continue
        torch.manual_seed(7)
        parent = build(base_yaml).eval()
        deployed_base = copy.deepcopy(parent).fuse(verbose=False)
        ref_prof = profile_model(deployed_base)
        log("reference", backbone=backbone, **ref_prof)
        for variant, suffix in VARIANTS.items():
            if args.variant and args.variant != variant:
                continue
            prefix = "R18" if backbone == "r18" else "Imp1"
            key = f"{prefix}_Neck{suffix}"
            cfg_path, extra_loss = MODEL_SPECS[key]
            assert not extra_loss
            deployed = verify_one(parent, ref_prof, key, variant, cfg_path, device)
            if args.bench:
                log("paired_timing", name=key, **measure_pair(deployed_base, deployed, device, args))


if __name__ == "__main__":
    main()
