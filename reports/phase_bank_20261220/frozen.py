"""Upper bounds on frozen native R18 weights, val only. (1) Boxes averaged over shifted inputs (four full passes, a reference only).
(2) ONE forward whose first layers run on several shifted copies with shared weights and are averaged at layer m: does the gain survive inside the network?
(3) boxes of two independently trained models averaged: how much box variance is private to one training run?
usage: frozen.py <label=weights> [label=weights] """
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
    def shift(x, d): return x if d == (0, 0) else F.pad(x, (d[0], 0, d[1], 0), mode="replicate")[:, :, :x.shape[2], :x.shape[3]]
    def run(m, shifts=((0, 0),), at=None):
        """at: layer index whose output is averaged over the shifts; 'spp' averages S3, S4, S5 of full backbones; None = plain"""
        B, S = [], []; L = list(m.model); c = torch.tensor(np.mean(shifts, 0) / 640).cuda()
        with torch.no_grad():
            for s in range(0, len(IM), 8):
                x0 = torch.from_numpy(IM[s:s + 8]).cuda().permute(0, 3, 1, 2).float() / 255; y = []
                if at is None: start, x = 0, shift(x0, shifts[0])
                elif at == "spp":
                    acc = [0, 0, 0]
                    for d in shifts:
                        x = shift(x0, d)
                        for i in range(8):
                            x = L[i](x)
                            if i >= 5: acc[i - 5] = acc[i - 5] + x / len(shifts)
                    y = [None] * 5 + acc; x, start = y[-1], 8
                else:
                    acc = 0
                    for d in shifts:
                        x = shift(x0, d)
                        for i in range(at + 1): x = L[i](x)
                        acc = acc + x / len(shifts)
                    y = [None] * at + [acc]; x, start = acc, at + 1
                for l in L[start:]:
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
            m = load(w); P[lab] = p0 = run(m, ((0, 0),)); R[lab] = ref = ex.submit(score.score, p0); jobs.append((lab + " plain", ref, None)); sh = {0: p0}
            if len(P) == 2: a, b = P; add(f"{a} boxes averaged with {b}", R[a], P[a], [P[b]]); add(f"{b} boxes averaged with {a}", R[b], P[b], [P[a]])
            for d in (1, 2, 3): sh[d] = run(m, ((d, d),)); flush()
            for ds in ((1,), (2,), (3,), (1, 2, 3)): add(f"{lab} boxes 0+{ds}", ref, p0, [sh[d] for d in ds])
            for at in (4, 5, "spp"):
                for ds in ((0, 1), (0, 2), (0, 3), (0, 1, 2, 3)): add(f"{lab} merged at {({4: 'S2', 5: 'S3', 'spp': 'S3+S4+S5'})[at]} diag {ds}", ref, run(m, [(d, d) for d in ds], at))
        flush(True)
if __name__ == "__main__": main()
