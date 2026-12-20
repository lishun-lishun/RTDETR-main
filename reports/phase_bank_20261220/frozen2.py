"""Second round on frozen weights: where is the cheapest place to merge, and which phases help? Shared weights, one forward, val only.
usage: frozen2.py <label=weights> ..."""
import os, sys
sys.path[:0] = [".", "reports/phase_bank_20261220"]
import score
def main():
    from concurrent.futures import ProcessPoolExecutor
    from UAV_Geometry_8Backbones_Suite.runtime import bind_gpu, dataset_config
    bind_gpu("0"); os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    import numpy as np, torch, torch.nn.functional as F
    from PhaseFDR_Suite.tools.evaluate import load_val
    IM, GT = load_val(dataset_config("DUT-Anti-UAV", "dataset/DUT-Anti-UAV.yaml", required=("val",)))
    SETS = {"2 diag": [(0, 0), (1, 1)], "2 anti": [(1, 0), (0, 1)], "2 horiz": [(0, 0), (1, 0)], "2x2": [(0, 0), (1, 0), (0, 1), (1, 1)], "3 diag": [(0, 0), (1, 1), (2, 2)]}
    AT = {"conv3": 3, "pool": 4, "S2.1": 5, "S2": 6, "S3": 7}
    def shift(x, d): return x if d == (0, 0) else F.pad(x, (d[0], 0, d[1], 0), mode="replicate")[:, :, :x.shape[2], :x.shape[3]]
    def run(m, shifts=((0, 0),), at=0):
        B, S = [], []; L = list(m.model); front = [L[0], L[1], L[2], L[3], *L[4].blocks, L[5]]; assert len(front) == 7; c = torch.tensor(np.mean(shifts, 0) / 640).cuda()
        with torch.no_grad():
            for s in range(0, len(IM), 8):
                x = torch.from_numpy(IM[s:s + 8]).cuda().permute(0, 3, 1, 2).float() / 255
                if at:
                    acc = 0
                    for d in shifts:
                        z = shift(x, d)
                        for l in front[:at]: z = l(z)
                        acc = acc + z / len(shifts)
                    x = acc
                for l in front[at:]: x = l(x)
                y = [None] * 5 + [x]
                for l in L[6:]:
                    if l.f != -1: x = y[l.f] if isinstance(l.f, int) else [x if j == -1 else y[j] for j in l.f]
                    x = l(x); y.append(x)
                o = x[0].double(); o[..., :2] -= c; B.append(o[..., :4].cpu().numpy()); S.append(o[..., 4].cpu().numpy())
        return np.concatenate(B), np.concatenate(S)
    def load(w): ck = torch.load(w, map_location="cpu", weights_only=False); return (ck.get("ema") or ck["model"]).float().eval().cuda()
    P, R, jobs = {}, {}, []
    with ProcessPoolExecutor(6, initializer=score.init, initargs=(GT,)) as ex:
        def flush(wait=False):
            while jobs and (wait or jobs[0][1].done()): n, f, r = jobs.pop(0); print(score.line(n, f.result(), None if r is None else r.result()), flush=True)
        def add(n, r, *a): jobs.append((n, ex.submit(score.score, *a), r)); flush(); return jobs[-1][1] if jobs else None
        for lab, w in (a.split("=") for a in sys.argv[1:]):
            m = load(w); p0 = run(m); ref = ex.submit(score.score, p0); jobs.append((lab + " plain", ref, None))
            for at, ks in (("S2", SETS), ("S2.1", ("2 diag", "2x2")), ("pool", ("2 diag", "2x2")), ("conv3", ("2 diag", "2x2")), ("S3", ("2x2",))):
                for k in ks: add(f"{lab} {k} merged after {at}", ref, run(m, SETS[k], AT[at]))
        flush(True)
if __name__ == "__main__": main()
