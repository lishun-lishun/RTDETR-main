"""Copy of reports/sharpness_20261219/finetune.py with the Neck arms of tdn.py.
Short fine-tune SCREEN (not a formal training): a frozen-start native R18 plus a candidate S3-lateral module, val only.
OneWarp itself (known formal gain about +1.2) is the yardstick that tells whether this screen can see an effect at all.
usage: finetune.py <weights> <arm> <epochs> <out.json> [seed] [--time]"""
import os, sys, json, time, math
sys.path[:0] = [".", "reports/neck_paths_20261219"]
import numpy as np
from pathlib import Path
from UAV_Geometry_8Backbones_Suite.runtime import bind_gpu, dataset_config
import torch, torch.nn as nn, torch.nn.functional as F
ARMS = dict(native=("native", None), onewarp=("onewarp", None), native_ssc=("native", "ssc"), onewarp_os3=("onewarp", "os3"), onewarp_s2fold=("onewarp", "s2fold"), native_os3=("native", "os3"), onewarp_ssc=("onewarp", "ssc"))
# SG: stochastic high-frequency gain x + g (x - B2 x) before the stem, g ~ U(lo, hi) per image, training only (gain_calib.py); g = 0 in eval
SG = {"_sg": (0., 1.), "_sgc": (-.4, .4)}
for _b, _g in (("native", "_sg"), ("onewarp", "_sgc")):
    ARMS[_b + _g], ARMS[_b + _g + "_ssc"] = (_b, None), (_b, "ssc")
ARMS.update(onewarp_tdn=("onewarp", "tdn"), onewarp_tdnx=("onewarp", "tdn_x"))
class SSC(nn.Module):
    """S3 + a(S3, D) * D + zero-init residual, D = S3(x) - S3(B x) with a fixed small blur B: the sharpness tangent."""
    def __init__(s):
        super().__init__(); t = torch.tensor([1., 10., 1.]) / 12; s.register_buffer("k", (t[:, None] * t[None]).expand(3, 1, 3, 3).clone())
        s.net = nn.Sequential(nn.Conv2d(256, 128, 1), nn.GroupNorm(8, 128), nn.ReLU(), nn.Conv2d(128, 128, 3, 1, 1, groups=128), nn.Conv2d(128, 256, 1)); nn.init.zeros_(s.net[-1].weight); nn.init.zeros_(s.net[-1].bias)
    def forward(s, s3, x, s2, stem):
        z = F.conv2d(F.pad(x, (1,) * 4, mode="replicate"), s.k, groups=3)
        for m in stem: z = m(z)
        d = s3 - z; a, r = s.net(torch.cat([s3, d], 1)).chunk(2, 1); s.alpha = a.detach().float().mean(); return s3 + a * d + r
class OS3(nn.Module):
    """One resampling: thin full-resolution features folded to stride 8 in a single step (all 64 phases kept)."""
    def __init__(s, src="image", c=16):
        super().__init__(); s.src = src
        s.a = nn.Sequential(nn.Conv2d(3, c, 3, 1, 1), nn.GroupNorm(4, c), nn.ReLU(), nn.Conv2d(c, c, 3, 1, 1), nn.GroupNorm(4, c), nn.ReLU()) if src == "image" else nn.Sequential(nn.Conv2d(64, 4 * c * 4, 1), nn.GroupNorm(4, 16 * c), nn.ReLU())
        s.f = nn.PixelUnshuffle(8 if src == "image" else 2); s.p = nn.Sequential(nn.Conv2d(64 * c, 128, 1), nn.GroupNorm(8, 128), nn.ReLU(), nn.Conv2d(128, 128, 3, 1, 1), nn.GroupNorm(8, 128), nn.ReLU(), nn.Conv2d(128, 128, 1)); nn.init.zeros_(s.p[-1].weight); nn.init.zeros_(s.p[-1].bias)
    def forward(s, s3, x, s2, stem): return s3 + s.p(s.f(s.a(x if s.src == "image" else s2)))
class Lateral(nn.Module):
    def __init__(s, old, new, L): super().__init__(); s.old, s.new = old, new; s.f, s.i, s.type = old.f, old.i, old.type; s.__dict__["ctx"] = {}; s.__dict__["stem"] = [L[i] for i in range(6)]
    def forward(s, s3):  # the hooks keep the first image/S2 of this pass (SSC re-runs the stem); cleared here for the next pass
        assert s.ctx["s2"].shape[0] == s3.shape[0] and s.ctx["x"].shape[-1] == 8 * s3.shape[-1]
        y = s.new(s3, s.ctx["x"], s.ctx["s2"], s.stem); s.ctx.clear(); return s.old(y)
def attach(model, kind):
    L = model.model
    with torch.random.fork_rng(devices=[]): torch.random.default_generator.manual_seed(7); new = SSC() if kind == "ssc" else OS3("image" if kind == "os3" else "s2")
    w = Lateral(L[17], new, L); L[17] = w; w.stem[0].register_forward_pre_hook(lambda m, a: w.ctx.setdefault("x", a[0]) is None or None)  # a hook must return None, otherwise it replaces the tensor
    w.stem[4].register_forward_hook(lambda m, a, o: w.ctx.setdefault("s2", o) is None or None); L[17].new.to(next(model.parameters()).device)
    return w
def main():
    bind_gpu("0"); from PhaseFDR_Suite.tools.evaluate import load_val; from PhaseFDR_Suite import stats; from OneWarp_Suite.data import OneWarpDataset
    from UAV_Scratch_8_Suite.train_single_exp import recipe; from ultralytics.cfg import get_cfg; from ultralytics.models.rtdetr.val import RTDETRDataset; from ultralytics.nn.tasks import RTDETRDetectionModel
    weights, arm, epochs, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]; seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0; aug, kind = ARMS[arm]; gain = next((v for k, v in sorted(SG.items(), reverse=True) if k + "_" in arm + "_"), None)
    t2 = torch.tensor([1., 2., 1.]).cuda() / 4; k2 = (t2[:, None] * t2[None]).expand(3, 1, 3, 3); print(arm, aug, kind, "gain", gain, flush=True)
    data = dataset_config("DUT-Anti-UAV", Path("dataset/DUT-Anti-UAV.yaml"), required=("train", "val")); hyp = get_cfg(overrides=dict(recipe(False), epochs=1, seed=0, workers=4, imgsz=640))
    ds = (OneWarpDataset if aug == "onewarp" else RTDETRDataset)(img_path=data["train"], imgsz=640, batch_size=8, augment=True, hyp=hyp, rect=False, cache=None, prefix="", data=data)
    torch.manual_seed(seed); np.random.seed(seed); ck = torch.load(weights, map_location="cpu", weights_only=False); model = (ck.get("ema") or ck["model"]).float().cuda(); model.args = hyp; model.criterion = None; del model.criterion
    import tdn
    if kind and kind.startswith("tdn"):
        acc = {}; hs = [model.model[i].register_forward_hook(lambda m, a, o, i=i: acc.setdefault(i, []).append(o.detach().mean((0, 2, 3)))) for i in (22, 25)]
        model.eval(); pre = load_val(data)[0][::13]  # channel means of F4/F5 only, no labels
        with torch.no_grad():
            for i in range(0, len(pre), 8): model(torch.from_numpy(pre[i:i + 8]).cuda().permute(0, 3, 1, 2).float() / 255)
        for h in hs: h.remove()
        mods = tdn.attach_tdn(model, kind, [torch.stack(acc[i]).mean(0) for i in (22, 25)]); w = None; new = {id(p) for p in mods.parameters()}
    else: w = attach(model, kind) if kind else None; new = {id(p) for p in w.new.parameters()} if w else set()
    for p in model.parameters(): p.requires_grad_(True)
    opt = torch.optim.AdamW([dict(params=[p for p in model.parameters() if id(p) not in new], lr=1e-4), dict(params=[p for p in model.parameters() if id(p) in new] or [nn.Parameter(torch.zeros(1).cuda())], lr=1e-3)], weight_decay=1e-4)
    dl = torch.utils.data.DataLoader(ds, 8, shuffle=True, num_workers=4, drop_last=True, collate_fn=ds.collate_fn, generator=torch.Generator().manual_seed(seed), persistent_workers=True)
    P = {k: v for k, v in model.state_dict().items() if v.is_floating_point()}; ema = {k: v.clone() for k, v in P.items()}; total = int(epochs * len(dl)); it = 0; t0 = time.time(); scaler = torch.amp.GradScaler("cuda", init_scale=1024.); run = 0.; log = []
    def mode():
        model.train()
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d): m.eval()
    IM, GT = load_val(data)
    def evaluate():
        keep = {k: v.clone() for k, v in P.items()}
        for k, v in P.items(): v.copy_(ema[k])
        model.eval(); b, s, al = [], [], []
        with torch.no_grad():
            for i in range(0, len(IM), 8):
                y = model(torch.from_numpy(IM[i:i + 8]).cuda().permute(0, 3, 1, 2).float() / 255)[0].double(); b.append(y[..., :4].cpu().numpy()); s.append(y[..., 4].cpu().numpy())
                if kind == "ssc": al.append(w.new.alpha.item())
        for k, v in P.items(): v.copy_(keep[k])
        b, s = np.concatenate(b), np.concatenate(s); u, l = stats.ultra(b, s, GT), stats.localization(b, s, GT, 0.); mode()
        z = np.array([np.sqrt(g[:, 2] * g[:, 3]).max() * 640 if len(g) else -1 for g in GT]); bins = {}
        for n, lo, hi in (("<16", 0, 16), ("16-64", 16, 64), (">=64", 64, 1e9)): k = np.nonzero((z >= lo) & (z < hi))[0]; bins[n] = round(stats.ultra(b[k], s[k], [GT[i] for i in k])["ap"], 2)
        return dict(iter=it, bins=bins, **{k: round(v, 3) for k, v in u.items()}, size_err=round(l["size_err"], 4), bias=round(l["size_bias_3_8"], 4), alpha=float(np.mean(al)) if al else None)
    log.append(evaluate()); print(arm, log[-1], flush=True); mode(); t0 = time.time()
    while it < total:
        for q in dl:
            lr = min(1, (it + 1) / 100) * (.5 + .5 * math.cos(math.pi * it / total)) 
            for g, r in zip(opt.param_groups, (1e-4, 1e-3)): g["lr"] = r * lr
            q = {k: v.cuda(non_blocking=True) if torch.is_tensor(v) else v for k, v in q.items()}; q["img"] = q["img"].float() / 255
            if gain:
                x = q["img"]; g = torch.empty(len(x), 1, 1, 1, device=x.device).uniform_(*gain); q["img"] = (x + g * (x - F.conv2d(F.pad(x, (1,) * 4, mode="replicate"), k2, groups=3))).clamp(0, 1)
            with torch.autocast("cuda", dtype=torch.float16): loss, _ = model.loss(q)
            scaler.scale(loss).backward(); scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), .1); scaler.step(opt); scaler.update(); opt.zero_grad(); it += 1; d = min(.998, it / (it + 10)); run += loss.item()
            with torch.no_grad():
                for k, v in P.items(): ema[k].lerp_(v, 1 - d)
            if it % 200 == 0: print(f"  {arm} it {it}/{total} loss {run / 200:.3f} {(time.time() - t0) / it:.3f} s/it mem {torch.cuda.max_memory_allocated() / 2**30:.1f}G", flush=True); run = 0.
            if "--time" in sys.argv and it == 60: print(f"{arm}: {(time.time() - t0) / 60:.3f} s/it, mem {torch.cuda.max_memory_allocated() / 2**30:.1f}G, loss {run / 60:.2f}"); return
            if it >= total or it % (2 * len(dl)) == 0: log.append(evaluate()); print(arm, log[-1], flush=True)
            if it >= total: break
    Path(out).write_text(json.dumps(dict(arm=arm, weights=weights, seed=seed, epochs=epochs, log=log)))
if __name__ == "__main__": main()
