"""Val-only association of the train-time probe with four full-detector interventions."""

import json
from contextlib import ExitStack
from itertools import zip_longest

import numpy as np
import torch

from .modules.mug_math import marginal_targets
from .modules.sure_core import MODES, probe_errors, utility_targets


@torch.no_grad()
def probe_rows(tap, x, batch, settings):
    """Recompute sampled probe targets AFTER inference. GT never participates in route selection."""
    if tap.training or tap.probe is None:
        raise ValueError("Proxy diagnostics need an unstripped validation checkpoint")
    z = tap.norm(tap.project(x))
    b, y, col, obj, geo, _, cls, box = probe_errors(tap, x, tap.near(z), tap.far(z), batch, settings)
    ell = cls + box * geo[:, None]
    marginal = tap.mode == "marginal"
    if marginal:
        policy = settings.get("mug_confidence", "shared")
        q, target, gain, gap, weights = marginal_targets(
            ell, settings["temperature"], settings["min_gap"], policy
        )
        conf = weights.mean(1)
    else:
        q, gap, conf = utility_targets(ell, settings["temperature"], settings["min_gap"])
    h, w = x.shape[-2:]
    rows = [dict(grid_hw=[h, w], targets=[], negative_yx=[]) for _ in x]
    indices = batch["batch_idx"].flatten().cpu()
    centers = batch["bboxes"][:, :2].float().cpu()
    lookup = {}
    for i, row in enumerate(rows):
        cells = (centers[indices == i] * torch.tensor([w, h])).long()
        for j, (cx, cy) in enumerate(cells.tolist()):
            key = (i, min(cy, h - 1), min(cx, w - 1))
            lookup[key] = j if key not in lookup else None
    for j, (i, cy, cx, fg, valid) in enumerate(
        zip(b.tolist(), y.tolist(), col.tolist(), obj.tolist(), geo.tolist())
    ):
        if not fg:
            rows[i]["negative_yx"].append([cy, cx])
        elif valid:
            idx = lookup[(i, cy, cx)]
            if idx is None:
                raise RuntimeError("Ambiguous cell received a geometry target")
            record = dict(gt_index=idx, q=q[j].tolist(), gap=gap[j].item(), confidence=conf[j].item())
            if marginal:
                record.update(
                    mug_target=target[j].tolist(),
                    mug_gain=gain[j].tolist(),
                    mug_confidence=weights[j].tolist(),
                    confidence_policy=policy,
                )
            rows[i]["targets"].append(record)
    return rows


def best_overlap(gt, boxes):
    """Best IoU among the ten highest scoring predictions, for one annotated object."""
    if not boxes:
        return 0.0
    det = np.asarray(sorted(boxes, key=lambda p: -p[4])[:10])[:, :4]
    wh = np.minimum(gt[2:], det[:, 2:]) - np.maximum(gt[:2], det[:, :2])
    inter = wh.clip(min=0).prod(1)
    union = (gt[2:] - gt[:2]).clip(min=0).prod() + (det[:, 2:] - det[:, :2]).clip(min=0).prod(1) - inter
    return float((inter / union.clip(min=1e-12)).max())


def compare_proxy(project):
    """Center the two measurements per GT to exclude between-object difficulty."""
    images = instances = usable = active = untied = agree = 0
    negatives = border = 0
    active_gates = np.zeros(2, dtype=int)
    gate_points = 0
    qq = ii = qi = 0.0
    with ExitStack() as stack:
        files = [
            stack.enter_context((project / m / "predictions.jsonl").open(encoding="utf-8"))
            for m in ("learned", *MODES)
        ]
        for lines in zip_longest(*files):
            if None in lines:
                raise ValueError("Unequal intervention lengths")
            base, *modes = map(json.loads, lines)
            if any(r["image"] != base["image"] or r["gt_xyxy"] != base["gt_xyxy"] for r in modes):
                raise ValueError("Interventions evaluated different images or annotations")
            images += 1
            instances += len(base["gt_xyxy"])
            h, w = base["probe"]["grid_hw"]
            for y, x in base["probe"]["negative_yx"]:
                negatives += 1
                border += int(y in (0, h - 1) or x in (0, w - 1))
            for t in base["probe"]["targets"]:
                gt = np.array(base["gt_xyxy"][t["gt_index"]])
                q = np.array(t["q"])
                ov = np.array([best_overlap(gt, r["pred_xyxy_score"]) for r in modes])
                usable += 1
                active += int(t["confidence"] > 0)
                if "mug_confidence" in t:
                    active_gates += np.asarray(t["mug_confidence"]) > 0
                    gate_points += 1
                if (q == q.max()).sum() == 1 and (ov == ov.max()).sum() == 1:
                    untied += 1
                    agree += int(q.argmax() == ov.argmax())
                q -= q.mean()
                ov -= ov.mean()
                qq += q @ q
                ii += ov @ ov
                qi += q @ ov
    return dict(
        modes=MODES,
        images=images,
        instances=instances,
        hard_negatives=negatives,
        border_negatives=border,
        border_fraction=border / negatives if negatives else None,
        unambiguous=usable,
        active=active,
        active_gate_counts=active_gates.tolist() if gate_points else None,
        within_gt_pearson_q_vs_best_iou_top10=float(qi / np.sqrt(qq * ii))
        if qq > 0 and ii > 0 and usable > 1
        else None,
        unique_winners=untied,
        winner_agreement=agree / untied if untied else None,
    )
