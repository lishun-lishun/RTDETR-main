import sys, copy; sys.path[:0] = [".", "reports/phase_bank_20261220"]
import torch, arms, phase_conv
torch.manual_seed(0); c = torch.nn.Conv2d(8, 12, 3, 2, 1, bias=False); p = phase_conv.PhaseConv2d(c); x = torch.rand(6, 8, 16, 16); sw = lambda t: torch.cat(t.chunk(2)[::-1])
print("Wo = We equals the shared-weight bank", (p(x) - c(x)).abs().max().item()); p.odd.data = torch.randn_like(p.odd); print("phase exchange commutes", (p(sw(x)) - sw(p(x))).abs().max().item(), " differs from shared", (p(x) - c(x)).abs().max().item())
A, B = (p.weight + p.odd) / 2, (p.weight - p.odd) / 2; f = torch.nn.functional.conv2d; a, b = x.chunk(2); print("A/B form", (p(x) - torch.cat([f(a, A, None, 2, 1) + f(b, B, None, 2, 1), f(b, A, None, 2, 1) + f(a, B, None, 2, 1)])).abs().max().item())
ck = torch.load("runs/uav_ablation/e0_baseline/seed0/weights/best.pt", map_location="cpu", weights_only=False); base = (ck.get("ema") or ck["model"]).float().eval(); x = torch.rand(2, 3, 320, 320); ref = {}
for kind in ("pb:s3:2d:mean", "pb:s3:2d:mean:hm", "pb:s3:2d:mean:pc", "lite+pb:s3:2d:mean:pc+tdn"):
    m = copy.deepcopy(base); new = arms.attach(m, kind); m.eval()
    with torch.no_grad(): ref[kind] = m.model[0](x)
    m.requires_grad_(True); m.zero_grad(); y = m(x)[1]; (y[0].square().sum() + y[1].sum()).backward(); odd = [q for n, q in m.named_parameters() if n.endswith(".odd")]
    print(kind, f"{sum(q.numel() for q in m.parameters()) / 1e6:.3f} M, converted {getattr(m.model[0], 'converted', 0)}, odd kernels {len(odd)} with grad {sum(q.grad is not None for q in odd)}, merge grad {m.model[0].merge.p.weight.grad.abs().sum().item() if m.model[0].merge is not None else None}")
print("start equals the bank", [(ref[k] - ref["pb:s3:2d:mean"]).abs().max().item() for k in list(ref)[1:3]])
