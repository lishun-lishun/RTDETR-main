"""Which Neck paths does a frozen native R18 use? One tensor at a time is replaced by its per-channel val mean. Val only.
Shows dependence of the trained model, not what a retrained network would need (finetune_cut.py tests that)."""
import os, sys
sys.path.insert(0, ".")
from UAV_Geometry_8Backbones_Suite.runtime import bind_gpu, dataset_config
bind_gpu("0"); os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
import numpy as np, torch
from PhaseFDR_Suite import stats
from PhaseFDR_Suite.tools.evaluate import load_val
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
images, gt = load_val(dataset_config("DUT-Anti-UAV", "dataset/DUT-Anti-UAV.yaml", required=("val",))); size = np.array([np.sqrt(g[:, 2] * g[:, 3]).max() * 640 if len(g) else -1 for g in gt])
TAP = (9, 10, 12, 15, 17, 20, 22, 23, 25)
# cut: (layer, input index or None for the output). Input cuts remove one edge only.
CUT = {"native": [], "F5 to decoder": [(26, 2)], "F4 to decoder": [(26, 1)], "F4+F5 to decoder (no PAN)": [(26, 1), (26, 2)], "AIFI skipped": "aifi", "S4 lateral": [(13, 1)], "Y5 into P4 (top-down 1)": [(13, 0)], "Y4 into P3 (top-down 2)": [(18, 0)], "S3 lateral": [(18, 1)]}
def forward(m, x, cut, mean, acc=None):
    y = []
    for i, l in enumerate(m.model):
        if l.f != -1: x = y[l.f] if isinstance(l.f, int) else [x if j == -1 else y[j] for j in l.f]
        if cut == "aifi" and i == 9: y.append(x); continue
        if cut and cut != "aifi":
            for a, b in cut:
                if a == i: x = list(x); x[b] = mean[i, b].expand_as(x[b]).contiguous()
        if acc is not None and isinstance(x, (list, tuple)):
            for b, t in enumerate(x): n, s = acc.get((i, b), (0, 0)); acc[i, b] = (n + len(t), s + t.double().mean((2, 3), True).sum(0, True))
        x = l(x); y.append(x)
    return x
W = {"E0": "runs/uav_ablation/e0_baseline/seed0/weights/best.pt", "B1": "runs/DEMO/01_Baseline_R18/weights/best.pt"}
if len(sys.argv) > 2: CUT = {k: v for k, v in CUT.items() if k == "native" or any(q in k for q in sys.argv[2].split(","))}  # cut.py B1 "no PAN,AIFI"
for name, w in W.items():
    if len(sys.argv) > 1 and name != sys.argv[1]: continue
    ck = torch.load(w, map_location="cpu", weights_only=False); m = (ck.get("ema") or ck["model"]).float().eval().cuda(); acc, mean, ref = {}, {}, None
    for lab, cut in CUT.items():
        B, S = [], []
        with torch.no_grad():
            for s in range(0, len(images), 4):
                o = forward(m, torch.from_numpy(images[s:s + 4]).cuda().permute(0, 3, 1, 2).float() / 255, cut, mean, acc if lab == "native" else None)[0].double(); B.append(o[..., :4].cpu().numpy()); S.append(o[..., 4].cpu().numpy())
        if lab == "native": mean = {k: (s / n).float() for k, (n, s) in acc.items()}
        B, S = np.concatenate(B), np.concatenate(S); r = []
        for lo, hi in ((-2, 1e9), (0, 16), (16, 64), (64, 1e9)):
            k = np.nonzero((size >= lo) & (size < hi))[0]; u = stats.ultra(B[k], S[k], [gt[i] for i in k]); r.append((u["ap50"], u["ap75"], u["ap"]))
        r = np.array(r); ref = r if ref is None else ref; d = r - ref if lab != "native" else r
        print(f"{name} {lab:<27} all " + "/".join(f"{v:+.2f}" for v in d[0]) + "   AP50:95 <16 / 16-64 / >=64 px " + " ".join(f"{v:+.2f}" for v in d[1:, 2]), flush=True)
