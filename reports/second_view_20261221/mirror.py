"""Can the mirrored copy be merged INSIDE the frozen network? Even input size: output cell j of the un-mirrored features of the mirrored image is
centred on pixel 8j+7, so after a roll by one cell it sits at 8j-1, i.e. the mirror already is the complementary phase.
Its channels mean something else (left edge <-> right edge), so a linear map P (128x128) is fitted on 200 train images:
P * roll(unmirror(F(mirror x))) ~ F(shift(x, 1 px)), the un-mirrored features at the same sampling positions. No other weight changes; val only for the result.
usage: mirror.py <label=weights> ..."""
import os, sys
sys.path[:0] = [".", "reports/second_view_20261221"]
import vscore as score
def main():
    from concurrent.futures import ProcessPoolExecutor
    from pathlib import Path
    from UAV_Geometry_8Backbones_Suite.runtime import bind_gpu, dataset_config
    bind_gpu("0"); os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    import cv2, numpy as np, torch, torch.nn.functional as F
    from PhaseFDR_Suite.tools.evaluate import load_val
    data = dataset_config("DUT-Anti-UAV", "dataset/DUT-Anti-UAV.yaml", required=("train", "val")); IM, GT = load_val(data)
    files = sorted(p for p in Path(data["train"]).iterdir() if p.suffix.lower() in (".jpg", ".png", ".jpeg"))[::26][:200]
    TR = np.stack([cv2.resize(cv2.imread(str(f)), (640, 640), interpolation=cv2.INTER_LINEAR)[..., ::-1] for f in files])
    def ten(a, s): return torch.from_numpy(a[s:s + 8].copy()).cuda().permute(0, 3, 1, 2).float() / 255
    def shift(x, dx, dy=0): return F.pad(x, (dx, 0, dy, 0), mode="replicate")[:, :, :x.shape[2], :x.shape[3]]
    def through(L, x, y, a, b):
        """layers a..b-1 with the output list y"""
        for l in L[a:b]:
            if l.f != -1: x = y[l.f] if isinstance(l.f, int) else [x if j == -1 else y[j] for j in l.f]
            x = l(x); y.append(x)
        return x
    def back(f): return shift(f.flip(3), 1)
    AT = {"S3": [5], "S3+S4+S5": [5, 6, 7], "X3": [19]}
    with torch.no_grad(), ProcessPoolExecutor(3, initializer=score.init, initargs=(GT,)) as ex:
        for lab, w in (a.split("=") for a in sys.argv[1:]):
            ck = torch.load(w, map_location="cpu", weights_only=False); L = list((ck.get("ema") or ck["model"]).float().eval().cuda().model); st = {}
            for dy in (0, 1):
                A = {i: [0, 0, 0] for i in (5, 6, 7, 19)}
                for s in range(0, len(TR), 8):
                    x = ten(TR, s); t, m = [], []; through(L, shift(x, 1, dy), t, 0, 20); through(L, shift(x, 0, dy).flip(3), m, 0, 20)
                    for i in A:
                        X, Y = (z[..., 1:].transpose(0, 1).flatten(1) for z in (back(m[i]), t[i])); X = torch.cat([X, torch.ones_like(X[:1])])
                        A[i][0] = A[i][0] + X @ X.T; A[i][1] = A[i][1] + X @ Y.T; A[i][2] = A[i][2] + torch.stack([Y.pow(2).sum(1), Y.sum(1)])
                for i, (xx, xy, yy) in A.items():
                    xx, xy, yy = xx.double(), xy.double(), yy.double(); P = torch.linalg.solve(xx + 1e-4 * xx.diagonal().mean() * torch.eye(len(xx)).cuda().double(), xy); res = (yy[0] - 2 * (P * xy).sum(0) + (P * (xx @ P)).sum(0)).sum(); tot = (yy[0] - yy[1] ** 2 / xx[-1, -1]).sum()
                    st[dy, i] = P.T.float(); print(f"{lab} dy={dy} layer {i}: a linear map explains {100 * (1 - res / tot):.1f}% of the variance", flush=True)
            torch.cuda.empty_cache()
            def mapped(f, P): return F.conv2d(f, P[:, :-1, None, None], P[:, -1])
            def run(mode, dy=1, a=.5):
                B, S = [], []
                for s in range(0, len(IM), 8):
                    x = ten(IM, s); y = []; off = [0, 0]
                    if mode == "plain": x = through(L, x, y, 0, len(L))
                    else:
                        at = AT[mode]; top = max(at) + 1; m = []; through(L, shift(x, 0, dy).flip(3), m, 0, top); through(L, x, y, 0, top); off = [-a, -a * dy]
                        for i in at: y[i] = (1 - a) * y[i] + a * mapped(back(m[i]), st[dy, i])
                        x = through(L, y[-1], y, top, len(L))
                    o = x[0].double(); o[..., 0] -= off[0] * -1 / 640; o[..., 1] -= off[1] * -1 / 640; B.append(o[..., :4].cpu().numpy()); S.append(o[..., 4].cpu().numpy())
                return np.concatenate(B), np.concatenate(S)
            ref = ex.submit(score.score, run("plain")); jobs = [(f"{lab} mirror merged at {m} dy={d}", ex.submit(score.score, run(m, d))) for m, d in (("S3", 0), ("S3", 1), ("S3+S4+S5", 1), ("X3", 1))]
            print(score.line(lab + " plain", ref.result()))
            for n, f in jobs: print(score.line(n, f.result(), ref.result()), flush=True)
if __name__ == "__main__": main()
