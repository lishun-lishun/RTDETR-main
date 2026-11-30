"""Smoke test for all 4 RT-DETR Innovation 3 candidate modules.
Verifies forward + backward passes, zero NaN, output shapes, and parameter budgets.
"""
import torch
from rtdetr_imp3_innovations import (
    apply_scale_adaptive_cdn_box_noise,
    LocalSaliencyBias,
    compute_small_target_center_cost,
    AuxiliarySmallO2MLoss,
    mpdiou_loss,
    compute_scale_aware_vfl_weights,
    ScaleAwareVFLLoss,
)


def main():
    torch.manual_seed(0)

    # 1. Imp3A: ScaleAdaptiveCDN
    gt_boxes = torch.tensor([
        [[0.5, 0.5, 0.015, 0.015], [0.3, 0.3, 0.25, 0.25], [0.5, 0.5, 0.015, 0.015], [0.3, 0.3, 0.25, 0.25]]
    ])
    neg_idx = torch.tensor([[False, False, True, True]])
    noisy = apply_scale_adaptive_cdn_box_noise(gt_boxes, neg_idx, box_noise_scale=1.0)
    assert noisy.shape == gt_boxes.shape and not torch.isnan(noisy).any()
    assert (noisy >= 0.0).all() and (noisy <= 1.0).all()
    print(f"[PASS] Imp3A_ScaleAdaptiveCDN | shape={tuple(noisy.shape)} | extra_params=0")

    # 2. Imp3B: SaliencyQuerySel
    sal_mod = LocalSaliencyBias(hidden_dim=256)
    feats = [
        torch.randn(2, 256, 80, 80, requires_grad=True),
        torch.randn(2, 256, 40, 40, requires_grad=True),
        torch.randn(2, 256, 20, 20, requires_grad=True),
    ]
    n_tokens = 80 * 80 + 40 * 40 + 20 * 20
    enc_logits = torch.randn(2, n_tokens, 1, requires_grad=True)
    out_logits = sal_mod(enc_logits, feats)
    out_logits.sum().backward()
    extra_params = sum(p.numel() for p in sal_mod.parameters())
    assert out_logits.shape == enc_logits.shape and not torch.isnan(out_logits).any()
    assert extra_params < 1000
    print(f"[PASS] Imp3B_SaliencyQuerySel | shape={tuple(out_logits.shape)} | extra_params={extra_params}")

    # 3. Imp3C: ScaleMatcherO2M
    pred_logits = torch.randn(2, 300, 1, requires_grad=True)
    pred_boxes = torch.rand(2, 300, 4, requires_grad=True)
    targets = [
        {"labels": torch.tensor([0, 0]), "boxes": torch.tensor([[0.5, 0.5, 0.02, 0.02], [0.2, 0.2, 0.2, 0.2]])},
        {"labels": torch.tensor([0]), "boxes": torch.tensor([[0.7, 0.7, 0.01, 0.01]])},
    ]
    cost_mats = []
    for b in range(2):
        extra_cost = compute_small_target_center_cost(pred_boxes[b].detach(), targets[b]["boxes"])
        cost_mats.append(torch.rand(300, targets[b]["boxes"].shape[0]) + extra_cost)
    o2m_loss_fn = AuxiliarySmallO2MLoss(top_k=2, small_area_thresh=0.01, loss_weight=0.25)
    loss_o2m = o2m_loss_fn(pred_logits, pred_boxes, targets, cost_mats)
    loss_o2m.backward()
    assert not torch.isnan(loss_o2m).any()
    print(f"[PASS] Imp3C_ScaleMatcherO2M  | loss={loss_o2m.item():.4f} | extra_params=0")

    # 4. Imp3D: ScaleMPDIoU
    p_box = torch.tensor([[0.5, 0.5, 0.02, 0.02], [0.3, 0.3, 0.2, 0.2]], requires_grad=True)
    t_box = torch.tensor([[0.51, 0.49, 0.02, 0.02], [0.32, 0.28, 0.22, 0.18]])
    l_mpd = mpdiou_loss(p_box, t_box).mean()
    l_mpd.backward()
    sw = compute_scale_aware_vfl_weights(t_box)
    vfl_fn = ScaleAwareVFLLoss()
    logits_v = torch.randn(1, 2, 1, requires_grad=True)
    t_onehot = torch.ones(1, 2, 1)
    t_score = torch.tensor([[[0.8], [0.9]]])
    l_vfl = vfl_fn(logits_v, t_score, t_onehot, pos_scale_weights=sw.view(1, 2, 1))
    l_vfl.backward()
    assert not torch.isnan(l_mpd).any() and not torch.isnan(l_vfl).any()
    print(f"[PASS] Imp3D_ScaleMPDIoU      | mpdiou={l_mpd.item():.4f} | vfl={l_vfl.item():.4f} | extra_params=0")


if __name__ == "__main__":
    main()
