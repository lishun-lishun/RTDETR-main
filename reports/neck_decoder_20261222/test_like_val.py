"""Test-like selection metrics on val (no test image or prediction is used).
  pooled   AP50:95 on all val images (the screen's number)
  tw       sum over size bins of (test image share) x (val AP of the bin); shares from size_mix.json (test labels only)
  vw       the same with val's own shares (sanity: close to pooled)
  new      AP50:95 on val images whose nearest train thumbnail distance >= 0.05 (DSF_Suite/data/val_nn_train.npy), ~16% of val
  seen     the other val images
usage: python test_like_val.py <ckpt.pt> ...   (screen checkpoints: dict(model=EMA model)); prints one row per model, appends JSON lines"""
import sys; sys.path[:0] = [".", "reports/phase_bank_20261220", "reports/sampling_consistent_20261221"]
import json
from pathlib import Path
import numpy as np, torch
from UAV_Geometry_8Backbones_Suite.runtime import dataset_config
from PhaseFDR_Suite.tools.evaluate import load_val
from PhaseFDR_Suite import stats
HERE = Path(__file__).parent
BINS = (("<8", 0, 8), ("8-16", 8, 16), ("16-32", 16, 32), ("32-64", 32, 64), (">=64", 64, 1e9))
mix = json.loads((HERE / "size_mix.json").read_text())
data = dataset_config("DUT-Anti-UAV", Path("dataset/DUT-Anti-UAV.yaml"), required=("train", "val")); IM, GT = load_val(data)
z = np.array([np.sqrt(g[:, 2] * g[:, 3]).max() * 640 if len(g) else -1 for g in GT])
seen = np.load("DSF_Suite/data/val_nn_train.npy") < 0.05
assert len(seen) == len(IM)


def ap(b, s, q):
    return stats.ultra(b[q], s[q], [GT[i] for i in q])["ap"]


print(f"val images {len(IM)}, new scenes {int((~seen).sum())}; test shares {mix['test']['image_share']}")
print(f"{'model':28s} pooled     tw     vw    new   seen | " + " ".join(f"{n:>6s}" for n, _, _ in BINS))
for p in sys.argv[1:]:
    m = torch.load(p, map_location="cpu", weights_only=False)["model"].cuda().eval(); b, s = [], []
    with torch.no_grad():
        for i in range(0, len(IM), 8):
            y = m(torch.from_numpy(IM[i:i + 8]).cuda().permute(0, 3, 1, 2).float() / 255)[0].double()
            b.append(y[..., :4].cpu().numpy()); s.append(y[..., 4].cpu().numpy())
    b, s = np.concatenate(b), np.concatenate(s); idx = np.arange(len(IM))
    per = {n: ap(b, s, idx[(z >= lo) & (z < hi)]) for n, lo, hi in BINS}
    row = dict(model=Path(p).stem, pooled=ap(b, s, idx), tw=sum(mix["test"]["image_share"][n] * v for n, v in per.items()),
               vw=sum(mix["val"]["image_share"][n] * v for n, v in per.items()), new=ap(b, s, idx[~seen]), seen=ap(b, s, idx[seen]), bins=per)
    print(f"{row['model']:28s} {row['pooled']:6.2f} {row['tw']:6.2f} {row['vw']:6.2f} {row['new']:6.2f} {row['seen']:6.2f} | "
          + " ".join(f"{v:6.2f}" for v in per.values()), flush=True)
    with (HERE / "test_like_val.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    del m; torch.cuda.empty_cache()
