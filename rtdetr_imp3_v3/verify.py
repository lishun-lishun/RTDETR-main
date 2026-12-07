"""Focused regression checks for the supervision-only switches."""

import sys
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rtdetr_neck_v5.verify import BASELINES, build, check_backward, torch
from RTDETR_Final_Paper_Suite.train_final_suite import IMP3_V3_CFG_DIR, MODEL_SPECS
from rtdetr_imp3_v3.criterion import Imp3V3Criterion, MODES, _box_penalty
from ultralytics.models.utils.loss import RTDETRDetectionLoss


def check_specific_terms():
    target = torch.tensor([[0.5, 0.5, 0.05, 0.04]])
    for mode in MODES[:3]:
        pred = (target + torch.tensor([[0.002, 0.001, 0.008, -0.003]])).requires_grad_()
        torch.testing.assert_close(_box_penalty(mode, target, target, (640, 640)), torch.zeros(()), atol=1e-6, rtol=0)
        term = _box_penalty(mode, pred, target, (640, 640))
        grad, = torch.autograd.grad(term, pred)
        assert term > 0 and torch.isfinite(grad).all() and grad.abs().sum() > 0, mode

    # An excessive classification term can override an exact geometric match.
    gt = torch.tensor([[0.5, 0.5, 0.1, 0.1]])
    labels = torch.zeros(1, dtype=torch.long)
    batch = {"bboxes": gt, "cls": labels, "gt_groups": [1]}
    boxes = torch.tensor([[[[0.5, 0.5, 0.1, 0.1], [0.6, 0.5, 0.1, 0.1]]]]).repeat(4, 1, 1, 1)
    scores = torch.tensor([[[[0.0], [3.0]]]]).repeat(4, 1, 1, 1)
    ambiguity = Imp3V3Criterion(1, "ambiguity_cost")
    assert ambiguity.matcher(boxes[-1], scores[-1], gt, labels, [1])[0][0].item() == 1
    assert ambiguity._special_matches(boxes, scores, batch)[0][0].item() == 0

    # Earlier decoder layers consistently agree with query 1.
    boxes[-1, 0, 1, 0] = 0.505
    boxes[1:3, 0, :, 0] = torch.tensor([0.9, 0.5])
    consensus = Imp3V3Criterion(1, "layer_consensus")
    assert consensus._special_matches(boxes, torch.zeros_like(scores), batch)[0][0].item() == 1

    scores = torch.zeros(1, 2, 1, requires_grad=True)
    near = torch.tensor([[[0.5, 0.5, 0.1, 0.1], [0.54, 0.5, 0.1, 0.1]]])
    pair = [(torch.tensor([0]), torch.tensor([0]))]
    rank = Imp3V3Criterion._local_rank(near, scores, gt, labels, [1], pair)
    grad, = torch.autograd.grad(rank, scores)
    assert rank > 0 and grad[0, 0, 0] < 0 < grad[0, 1, 0]
    meta = {"dn_pos_idx": [torch.tensor([0])], "dn_num_group": 1, "dn_num_split": [2, 300]}
    dn = Imp3V3Criterion(1, "dn_pair_margin")._dn_rank(near.unsqueeze(0), scores.unsqueeze(0), batch, meta)
    grad, = torch.autograd.grad(dn, scores)
    assert dn > 0 and grad[0, 0, 0] < 0 < grad[0, 1, 0]

    quality = Imp3V3Criterion(1, "tight_quality")
    quality._use_main_terms = True
    pos = torch.zeros(1, 2, dtype=torch.long)
    ious = torch.tensor([[0.55, 0.85]])
    original = RTDETRDetectionLoss(nc=1, use_vfl=True)
    logits = torch.tensor([[[1.0], [0.0]]])
    assert quality._get_loss_class(logits, pos, ious, 2)["loss_class"] != original._get_loss_class(
        logits, pos, ious, 2)["loss_class"]


def main():
    check_specific_terms()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    selections = [spec for spec in MODEL_SPECS.values() if spec[0].parent == IMP3_V3_CFG_DIR]
    assert len(selections) == len(MODES)
    torch.manual_seed(0)
    baseline = build(BASELINES["r18"]).eval()
    x = torch.rand(1, 3, 192, 256)
    with torch.no_grad():
        expected = baseline(x)[0]
    fused_params = sum(p.numel() for p in deepcopy(baseline).fuse(verbose=False).parameters())
    for path, patch in selections:
        torch.manual_seed(0)
        model = build(path).eval()
        assert not patch and model.yaml["backbone"] == baseline.yaml["backbone"]
        torch.testing.assert_close(model.state_dict(), baseline.state_dict(), rtol=0, atol=0)
        with torch.no_grad():
            torch.testing.assert_close(model(x)[0], expected, rtol=0, atol=0)
        assert sum(p.numel() for p in deepcopy(model).fuse(verbose=False).parameters()) == fused_params
        check_backward(model, torch.device("cpu"))
        if device.type == "cuda":
            check_backward(model, device)
        assert isinstance(model.criterion, Imp3V3Criterion)
        assert not model.criterion._pending_main and model.criterion._final_matches is None
        print("PASS", path.stem, device, flush=True)


if __name__ == "__main__":
    main()
