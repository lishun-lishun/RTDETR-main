"""GT size mix of val and test (labels only; no image, no model). Size = sqrt(w*h) * 640 in the stretched 640 input,
binned per image by its largest GT, as the screen and par_ablate bin val. Writes size_mix.json next to this file."""
import sys; sys.path.insert(0, ".")
import json
from pathlib import Path
import numpy as np
from UAV_Geometry_8Backbones_Suite.runtime import dataset_config
from SubStride_Suite.tools.diagnose import load_split
BINS = (("<8", 0, 8), ("8-16", 8, 16), ("16-32", 16, 32), ("32-64", 32, 64), (">=64", 64, 1e9))
data = dataset_config("DUT-Anti-UAV", Path("dataset/DUT-Anti-UAV.yaml"), required=("val", "test"))
out = {}
for split in ("val", "test"):
    ims, labels = load_split(data[split], 0)
    img, gts, empty = [], [], 0
    for p in ims:
        lp = labels / (p.stem + ".txt")
        g = np.loadtxt(lp, ndmin=2)[:, 1:5] if lp.is_file() and lp.stat().st_size else np.zeros((0, 4))
        if not len(g):
            empty += 1; continue
        s = np.sqrt(g[:, 2] * g[:, 3]) * 640; img.append(s.max()); gts.extend(s.tolist())
    img, gts = np.array(img), np.array(gts)
    out[split] = dict(images=len(ims), empty=empty, gts=len(gts),
                      image_share={n: round(float(((img >= lo) & (img < hi)).mean()), 4) for n, lo, hi in BINS},
                      image_count={n: int(((img >= lo) & (img < hi)).sum()) for n, lo, hi in BINS},
                      gt_share={n: round(float(((gts >= lo) & (gts < hi)).mean()), 4) for n, lo, hi in BINS})
    print(split, json.dumps(out[split]))
Path(__file__).with_name("size_mix.json").write_text(json.dumps(out, indent=1))
