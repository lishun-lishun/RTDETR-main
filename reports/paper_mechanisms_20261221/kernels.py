"""Are the trained 3x3 kernels low-pass (premise of EagleConv)? Share of kernel energy at low frequency, against random initialisation; effective number of distinct filters per layer (premise of FDConv).
low = mean |K(f)|^2 over max-norm f <= .125 divided by the mean over all f; 1 = flat. dc>nyq = share of kernels whose response at DC exceeds the one at Nyquist (.5,.5)
usage: kernels.py <label=weights> ..."""
import sys
sys.path[:0] = ["."]
import numpy as np, torch, torch.nn as nn
def stat(w):
    k = w.flatten(0, 1).double(); F = torch.fft.fft2(k, s=(32, 32)).abs() ** 2; f = torch.fft.fftfreq(32).abs(); r = torch.maximum(f[:, None], f[None]); e = F.sum(0)
    lo = (e[r <= .125].mean() / e.mean()).item(); hi = (e[r > .25].mean() / e.mean()).item(); v = k.flatten(1); s = torch.linalg.svdvals(v / v.norm(dim=1, keepdim=True).clamp(min=1e-12)) ** 2; p = s / s.sum()
    return lo, hi, (F[:, 0, 0] > F[:, 16, 16]).double().mean().item() * 100, torch.exp(-(p * (p + 1e-15).log()).sum()).item()
for a in sys.argv[1:]:
    lab, w = a.split("="); ck = torch.load(w, map_location="cpu", weights_only=False); m = (ck.get("ema") or ck["model"]).float(); G = {}
    for n, c in m.model[:8].named_modules():
        if isinstance(c, nn.Conv2d) and c.kernel_size == (3, 3): G.setdefault({0: "stem", 1: "stem", 2: "stem", 4: "S2", 5: "S3", 6: "S4", 7: "S5"}[int(n.split(".")[0])], []).append(c.weight.data)
    print(f"{lab}: stage, low-band energy, high-band energy, % kernels with DC > Nyquist, distinct spatial shapes (max 9) | random kernels of the same size")
    for g, W in G.items(): r = np.mean([stat(x) for x in W], 0); q = np.mean([stat(torch.randn_like(x)) for x in W], 0); print(f"  {g:5} {r[0]:5.2f} {r[1]:5.2f} {r[2]:5.1f} {r[3]:5.2f} | {q[0]:5.2f} {q[1]:5.2f} {q[2]:5.1f} {q[3]:5.2f}")
