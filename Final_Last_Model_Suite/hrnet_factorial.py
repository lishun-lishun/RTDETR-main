"""Full-W18 A/B/C ablations. A changes the backbone, B the upsampler, C the matcher."""

from copy import deepcopy
from pathlib import Path

import yaml


FACTORS = {
    "01_Baseline_R18": "",
    "02_Baseline_HRNet": "",
    "03_HRNet_Detail": "A",
    "04_HRNet_GuidedUp": "B",
    "05_HRNet_AmbiguityCost": "C",
    "06_HRNet_Detail_GuidedUp": "AB",
    "07_HRNet_Detail_AmbiguityCost": "AC",
    "08_HRNet_GuidedUp_AmbiguityCost": "BC",
    "09_HRNet_Detail_GuidedUp_AmbiguityCost": "ABC",
}


def output_dir(dataset, seed):
    return Path(__file__).resolve().parents[1] / "muchuan_final_model" / "hrnet_factorial" / f"seed{seed}" / dataset


def comparison_rows(results, training):
    scores = {r["model"]: r for r in results}
    epochs = {r["model"]: r["epochs"] for r in training}
    metrics = ("mAP50", "mAP75", "mAP50_95")
    rows = []
    for name, factors in FACTORS.items():
        if len(factors) not in (1, 3):
            continue
        refs = [n for n, f in FACTORS.items() if n != name and (len(factors) == 3 or not f)]
        group = [name, *refs]
        label = "其余八组" if len(factors) == 3 else "两条基线"
        if any(n not in scores for n in group):
            rows.append([name, label, "—", "—", "—", "等待权重"])
            continue
        margins = [100 * (scores[name][k] - max(scores[n][k] for n in refs)) for k in metrics]
        if not all(epochs.get(n) == 150 for n in group):
            verdict = "阶段性结果"
        else:
            verdict = "三项均超过" if min(margins) > 0 else "未全部超过"
        rows.append([name, label, *(f"{v:+.2f}" for v in margins), verdict])
    return rows


def prepare_configs(directory):
    sources = Path(__file__).resolve().parent / "configs"
    base = yaml.safe_load((sources / "02_Baseline_HRNet.yaml").read_text(encoding="utf-8"))
    # Global layer 12 upsamples layer 11; layer 1 is native P3.
    if base["backbone"][0][2] != "BaseHRNetV2W18" or base["head"][8] != [-1, 1, "nn.Upsample", ["None", 2, "nearest"]]:
        raise ValueError("Expected the full W18 baseline and its P4-to-P3 nearest upsampler")
    directory.mkdir(parents=True, exist_ok=True)
    for name, factors in FACTORS.items():
        if not factors:
            content = (sources / f"{name}.yaml").read_text(encoding="utf-8")
        else:
            cfg = deepcopy(base)
            if "A" in factors:
                cfg["backbone"][0][2] = "DetailReadoutHRNet"
            if "B" in factors:
                cfg["head"][8] = [[11, 1], 1, "GuidedCellUpsample", [8]]
            if "C" in factors:
                cfg["imp3_v3"] = "ambiguity_cost"
            content = yaml.safe_dump(cfg, sort_keys=False)
        target = directory / f"{name}.yaml"
        if not target.exists() or target.read_text(encoding="utf-8") != content:
            target.write_text(content, encoding="utf-8")
