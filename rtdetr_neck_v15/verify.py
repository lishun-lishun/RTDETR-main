"""Run from the repository root with python rtdetr_neck_v15/verify.py."""

import sys
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from RTDETR_Final_Paper_Suite.train_final_suite import MODEL_SPECS, NECK_V15_CFG_DIR
from rtdetr_neck_v5.verify import build, check_backward, check_forward, forward_pre_decoder, profile_model
import torch


def paired_model(path):
    torch.manual_seed(0)
    return build(path).eval()


@torch.no_grad()
def check_folding(model):
    # Test the actual readout indices, including N42's early P4. Nontrivial statistics
    # are essential: a missing branch offset or DC transfer can pass with default BNs.
    model.cpu().double().eval()
    for layer in model.model[8:-1].modules():
        if isinstance(layer, torch.nn.BatchNorm2d):
            layer.running_mean.uniform_(-0.4, 0.4)
            layer.running_var.uniform_(0.4, 1.6)
            if layer.affine:
                layer.weight.uniform_(0.5, 1.5)
                layer.bias.uniform_(-0.25, 0.25)
    x = torch.randn(1, 3, 160, 224, dtype=torch.float64)
    expected = forward_pre_decoder(model, x)
    model.fuse(verbose=False)
    actual = forward_pre_decoder(model, x)
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
    assert not any(p.requires_grad for p in model.parameters())
    return model.float()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    baseline = paired_model(MODEL_SPECS["Baseline_R18"][0])
    reference = dict(baseline.named_parameters())
    budget = profile_model(deepcopy(baseline).fuse(verbose=False))
    assert budget["gflops_640"] > 0
    print("Baseline_R18", sum(p.numel() for p in reference.values()), budget, flush=True)

    variants = {key: spec for key, spec in MODEL_SPECS.items() if spec[0].parent == NECK_V15_CFG_DIR}
    assert len(variants) == 6
    for key, (path, use_inner_nwd) in variants.items():
        candidate = paired_model(path)
        assert not use_inner_nwd and candidate.yaml["backbone"] == baseline.yaml["backbone"]
        torch.testing.assert_close(dict(candidate.named_parameters()), reference, rtol=0, atol=0)
        check_backward(candidate, device)
        deployed = check_folding(candidate)
        assert profile_model(deployed) == budget, key
        check_forward(deployed, device)
        print("PASS", key, device, flush=True)


if __name__ == "__main__":
    main()
