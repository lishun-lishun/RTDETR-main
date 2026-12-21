"""Which SECOND VIEW of the image is worth the most? Frozen native R18, val only, full passes, so these are ceilings, not methods.
Views: shift by (1,1) px (today's dual phase), horizontal mirror, mirror of the shifted image, other input scales.
usage: views.py <label=weights> ..."""
import os, sys
sys.path[:0] = [".", "reports/second_view_20261221"]
import vscore as score
def main():
    from concurrent.futures import ProcessPoolExecutor
    from UAV_Geometry_8Backbones_Suite.runtime import bind_gpu, dataset_config
    bind_gpu("0"); os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    import numpy as np, torch, torch.nn.functional as F
    from PhaseFDR_Suite.tools.evaluate import load_val
    IM, GT = load_val(dataset_config("DUT-Anti-UAV", "dataset/DUT-Anti-UAV.yaml", required=("val",)))
    def shift(x, d): return F.pad(x, (d, 0, d, 0), mode="replicate")[:, :, :x.shape[2], :x.shape[3]] if d else x
    def run(m, d=0, flip=False, size=640):
        B, S = [], []
        with torch.no_grad():
            for s in range(0, len(IM), 8):
                x = shift(torch.from_numpy(IM[s:s + 8]).cuda().permute(0, 3, 1, 2).float() / 255, d)
                if size != 640: x = F.interpolate(x, (size, size), mode="bilinear", antialias=size < 640, align_corners=False)
                if flip: x = x.flip(3)
                o = m(x)[0].double()
                if flip: o[..., 0] = 1 - o[..., 0]
                o[..., :2] -= d / 640; B.append(o[..., :4].cpu().numpy()); S.append(o[..., 4].cpu().numpy())
        return np.concatenate(B), np.concatenate(S)
    V = {"shift1": dict(d=1), "mirror": dict(flip=True), "mirror+shift1": dict(d=1, flip=True), "scale512": dict(size=512), "scale576": dict(size=576), "scale736": dict(size=736), "scale800": dict(size=800)}
    G = [(v,) for v in V] + [("mirror", "shift1"), ("mirror", "shift1", "mirror+shift1"), ("scale800", "mirror"), ("scale800", "shift1")]
    with ProcessPoolExecutor(6, initializer=score.init, initargs=(GT,)) as ex:
        for lab, w in (a.split("=") for a in sys.argv[1:]):
            ck = torch.load(w, map_location="cpu", weights_only=False); m = (ck.get("ema") or ck["model"]).float().eval().cuda()
            p0 = run(m); P = {k: run(m, **v) for k, v in V.items()}; ref = ex.submit(score.score, p0); print(score.line(lab + " plain", ref.result()), flush=True)
            alone = {k: ex.submit(score.score, P[k]) for k in V}; jobs = {(g, q): ex.submit(score.score, p0, [P[k] for k in g], q) for g in G for q in (False, True)}
            for k, f in alone.items(): print(score.line(f"{lab} only {k}", f.result(), ref.result()))
            for (g, q), f in jobs.items(): print(score.line(f"{lab} {'box+score' if q else 'box'} 0+{'+'.join(g)}", f.result(), ref.result()), flush=True)
if __name__ == "__main__": main()
