"""CPU check: at the start every bank equals the plain mean of the phases; all new parameters get gradients; parameter counts."""
import sys, copy; sys.path[:0] = [".", "reports/phase_bank_20261220"]
import torch, arms
ck = torch.load("runs/uav_ablation/e0_baseline/seed0/weights/best.pt", map_location="cpu", weights_only=False); base = (ck.get("ema") or ck["model"]).float().eval(); x = torch.rand(2, 3, 320, 320); n0 = sum(p.numel() for p in base.parameters())
for kind in ("pb:pool:2d", "pb:s21:22", "pb:s2:2d", "pb:s2:22", "pb:s3:2d", "x2:s2", "pb:s2:2d+tdn", "psd"):
    m = copy.deepcopy(base); new = arms.attach(m, kind); m.eval()
    if kind == "x2:s2":
        with torch.no_grad(): print("x2 equals native", (m(x)[0] - base(x)[0]).abs().max().item())
    if kind == "pb:s2:2d":
        with torch.no_grad():
            f = lambda z: torch.nn.Sequential(*base.model[:5])(z); sh = torch.nn.functional.pad(x, (1, 0, 1, 0), mode="replicate")[:, :, :320, :320]; print("bank equals mean of phases", (m.model[0](x) - (f(x) + f(sh)) / 2).abs().max().item())
    m.requires_grad_(True); m.model[-1].training = False; y = m(x)[1]; (y[0].square().sum() + y[1].sum()).backward(); print(kind, "params", round(sum(p.numel() for p in m.parameters()) / 1e6, 3), f"(native {n0 / 1e6:.3f})", "new", sum(p.numel() for p in new), "with grad", sum(p.grad is not None for p in new), "/", len(new), "offset", getattr(m, "phase_offset", None))
