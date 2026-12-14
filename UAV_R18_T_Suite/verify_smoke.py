"""Audit the 2-epoch scratch runs and test their saved detectors on the copied validation images."""
import argparse
import csv
import math
import sys
from pathlib import Path

import cv2
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from UAV_Geometry_8Backbones_Suite.runtime import DATASETS, SMOKE_SAMPLES
from UAV_Geometry_8Backbones_Suite.speed_gate import capture, prediction_error
from UAV_Geometry_8Backbones_Suite.train_single_exp import run_parent
from UAV_R18_T_Suite import specs
from UAV_Scratch_8_Suite.evaluate import verify_runs
from UAV_Scratch_8_Suite.model import validate_graph
from ultralytics import RTDETR


def predictions(model, x):
    logits = []
    hook = model.model[-1].enc_score_head.register_forward_hook(lambda _m, _a, y: logits.append(y))
    try:
        pred, _ = capture(model, x)
    finally:
        hook.remove()
    return pred, logits[0]


@torch.no_grad()
def reload_check(run, audit):
    model = RTDETR(str(run / "weights/best.pt")).model.cpu().float().eval()
    validate_graph(model, run.name, specs)
    images = []
    for path in sorted((run / "_data/images/val").iterdir()):
        rgb = cv2.cvtColor(cv2.resize(cv2.imread(str(path)), (640, 640)), cv2.COLOR_BGR2RGB)
        images.append(torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float().div(255))
    if (len(images) != SMOKE_SAMPLES["val"] or audit["val_images"] != len(images)
            or audit["train_images"] != SMOKE_SAMPLES["train"]):
        raise ValueError(f"Unexpected smoke dataset for {run.name}")

    before = [predictions(model, x) for x in images]
    model.fuse(verbose=False)
    errors, aligned, swaps, logit_error = [], [], 0, []
    for x, (original, scores) in zip(images, before):
        fused, after = predictions(model, x)
        err = prediction_error(original, fused)
        errors.append(err)
        diff = (scores - after).abs().max().item()
        logit_error.append(diff)
        first = scores[0, :, 0].topk(300).indices
        second = after[0, :, 0].topk(300).indices
        changed = len(set(first.tolist()) - set(second.tolist()))
        if changed:
            margin = scores[0, :, 0].topk(301).values
            if margin[299] - margin[300] > 2 * diff:
                raise RuntimeError(f"Top-k change not explained by roundoff in {run.name}")
            # Keep the raw discrepancy and isolate decoder error at identical anchors.
            handle = model.model[-1].enc_score_head.register_forward_hook(lambda *_: scores)
            try:
                err = prediction_error(original, capture(model, x)[0])
            finally:
                handle.remove()
        swaps += changed
        aligned.append(err)
    if not all(math.isfinite(v) and v <= 1e-4 for v in [*logit_error, *aligned]):
        raise RuntimeError(f"Fusion discrepancy in {run.name}: {aligned}, {logit_error}")
    with (run / "results.csv").open(encoding="utf-8-sig", newline="") as stream:
        last = list(csv.DictReader(stream, skipinitialspace=True))[-1]
    return dict(name=run.name, epochs=last["epoch"], train_images=audit["train_images"],
                val_images=audit["val_images"], source=audit["source"], tf32=audit["tf32"],
                **{k: audit["recipe"][k] for k in ("seed", "batch", "amp", "pretrained", "optimizer",
                                                    "momentum", "lrf", "cos_lr", "warmup_epochs", "deterministic")},
                **{k: last[k] for k in ("train/giou_loss", "train/cls_loss", "train/l1_loss")},
                best_reloaded=True, changed_queries=swaps, max_logit_error=max(logit_error),
                max_raw_error=max(errors), max_aligned_error=max(aligned),
                initial_head_sha256=audit["initial_head_sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=specs.PROJECT)
    parser.add_argument("--dataset", choices=DATASETS, default=DATASETS[0])
    parser.add_argument("--only", default="all")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    names = specs.select(args.only)
    parent = run_parent(args.project, args.dataset, True)
    audits = verify_runs(parent, names, True)
    rows = []
    for name in names:
        row = reload_check(parent / name, audits[name])
        rows.append(row)
        print(f"[RELOADED] {name} changed_queries={row['changed_queries']} "
              f"raw_error={row['max_raw_error']:.3g} aligned_error={row['max_aligned_error']:.3g}")
    with (parent / "smoke.tsv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
