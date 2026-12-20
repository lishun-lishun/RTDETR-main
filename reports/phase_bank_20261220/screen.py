"""Copy of reports/sharpness_20261219/finetune.py with the structures of arms.py. Arm = <aug>[_<structure>], e.g. onewarp or onewarp_pb2.
Short fine-tune SCREEN (not a formal training): a frozen-start native R18 plus a candidate S3-lateral module, val only.
OneWarp itself (known formal gain about +1.2) is the yardstick that tells whether this screen can see an effect at all.
usage: screen.py <weights> <arm> <epochs> <out.json> [seed] [--time] [--save]"""
import os, sys, json, time, math
sys.path[:0] = [".", "reports/phase_bank_20261220"]
import numpy as np
from pathlib import Path
from UAV_Geometry_8Backbones_Suite.runtime import bind_gpu, dataset_config
import torch, torch.nn as nn, torch.nn.functional as F
def main():
    skip = Path(sys.argv[4]).with_name("skip.txt")
    if skip.exists() and sys.argv[2] in skip.read_text().split(): print("skipped"); return
    hold = skip.with_name("hold.txt")
    while hold.exists() and sys.argv[2] in hold.read_text().split(): time.sleep(2)  # before anything touches the GPU
    bind_gpu("0"); from PhaseFDR_Suite.tools.evaluate import load_val; from PhaseFDR_Suite import stats; from OneWarp_Suite.data import OneWarpDataset
    from UAV_Scratch_8_Suite.train_single_exp import recipe; from ultralytics.cfg import get_cfg; from ultralytics.models.rtdetr.val import RTDETRDataset; from ultralytics.nn.tasks import RTDETRDetectionModel
    weights, arm, epochs, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]; seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0; aug, _, kind = arm.partition("_")
    print(arm, aug, kind, flush=True)
    data = dataset_config("DUT-Anti-UAV", Path("dataset/DUT-Anti-UAV.yaml"), required=("train", "val")); hyp = get_cfg(overrides=dict(recipe(False), epochs=1, seed=0, workers=4, imgsz=640))
    ds = (OneWarpDataset if aug == "onewarp" else RTDETRDataset)(img_path=data["train"], imgsz=640, batch_size=8, augment=True, hyp=hyp, rect=False, cache=None, prefix="", data=data)
    torch.manual_seed(seed); np.random.seed(seed); ck = torch.load(weights, map_location="cpu", weights_only=False); model = (ck.get("ema") or ck["model"]).float().cuda(); model.args = hyp; model.criterion = None; del model.criterion
    import arms
    w = None; new = {id(p) for p in arms.attach(model, kind)} if kind else set(); off = torch.tensor(getattr(model, "phase_offset", (0., 0.))).cuda()  # the merged features sit between the phases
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
                y = model(torch.from_numpy(IM[i:i + 8]).cuda().permute(0, 3, 1, 2).float() / 255)[0].double(); y[..., :2] -= off; b.append(y[..., :4].cpu().numpy()); s.append(y[..., 4].cpu().numpy())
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
            q = {k: v.cuda(non_blocking=True) if torch.is_tensor(v) else v for k, v in q.items()}; q["img"] = q["img"].float() / 255; q["bboxes"] = q["bboxes"].clone(); q["bboxes"][:, :2] += off
            with torch.autocast("cuda", dtype=torch.float16): loss, _ = model.loss(q)
            scaler.scale(loss).backward(); scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), .1); scaler.step(opt); scaler.update(); opt.zero_grad(); it += 1; d = min(.998, it / (it + 10)); run += loss.item()
            with torch.no_grad():
                for k, v in P.items(): ema[k].lerp_(v, 1 - d)
            if it % 200 == 0: print(f"  {arm} it {it}/{total} loss {run / 200:.3f} {(time.time() - t0) / it:.3f} s/it mem {torch.cuda.max_memory_allocated() / 2**30:.1f}G", flush=True); run = 0.
            if "--time" in sys.argv and it == 60: print(f"{arm}: {(time.time() - t0) / 60:.3f} s/it, mem {torch.cuda.max_memory_allocated() / 2**30:.1f}G, loss {run / 60:.2f}"); return
            if it >= total or it % (2 * len(dl)) == 0: log.append(evaluate()); print(arm, log[-1], flush=True)
            if it >= total: break
    if "--save" in sys.argv:
        with torch.no_grad():
            for k, v in P.items(): v.copy_(ema[k])
        torch.save(dict(model=model.float().cpu()), str(Path(out).with_suffix(".pt")))
    Path(out).write_text(json.dumps(dict(arm=arm, weights=weights, seed=seed, epochs=epochs, log=log)))
if __name__ == "__main__": main()
