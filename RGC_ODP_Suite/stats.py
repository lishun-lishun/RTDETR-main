"""Accuracy (Ultralytics + COCO on 300 boxes), RGC-ODP mechanism probes (effective rank & <8 px contrast), and 2x2 verdicts."""

import numpy as np

from PhaseFDR_Suite.stats import (
    QUERIES,
    background,
    check_boxes,
    coco,
    deltas,
    jitter,
    localization,
    phase_average,
    ultra,
)

RULES = dict(
    ap=0.5,         # Paired mean val AP50:95 gain >= +0.50, every seed > 0
    ap75=0.8,       # Paired mean val AP75 gain >= +0.80
    ap50=-0.1,      # Paired mean val AP50 gain >= -0.10
    m3_rank_lift=1.5,  # ODP mechanism: M3 effective rank ratio >= 1.5x over paired control
)


def _eff_rank_from_moments(n_pts: int, sum_v, sum_cov) -> dict:
    import torch

    mu = sum_v / max(1, n_pts)
    cov = sum_cov / max(1, n_pts) - mu[:, None] @ mu[None, :]
    eig = torch.linalg.eigvalsh(cov).clamp_min(0).flip(0)
    total = float(eig.sum().item())
    if total <= 1e-12:
        return dict(eff_rank=1.0, dims_99=1, channels=int(len(eig)))
    p = eig / total
    er = float(torch.exp(-(p * (p + 1e-12).log()).sum()).item())
    n99 = int((p.cumsum(0) < 0.99).sum().item()) + 1
    return dict(eff_rank=round(er, 3), dims_99=n99, channels=int(len(eig)))


def representation_probe(model, images, gt, batch: int = 8) -> dict:
    """Measure true Decoder memory effective rank (projS5, M3, M4), <8 px X3/latP3 local contrast preservation,
    and active Gram-Schmidt orthogonality max |cos(G_perp, H_sem)| on val.
    """
    import torch

    head = model.model[-1]
    cap = {}
    hooks = [
        model.model[idx].register_forward_hook(lambda mod, a, o, k=k: cap.__setitem__(k, o.detach()))
        for k, idx in (("projS5", 8), ("latP3", 17), ("X3", 19), ("F4", 22))
    ]
    for idx in (14, 19):
        if hasattr(model.model[idx], "odp_geo_up"):
            model.model[idx].odp_keep_diag = True

    acc = {}

    def add_cov(name: str, feat_bchw: torch.Tensor, step: int):
        c = feat_bchw.shape[1]
        flat = feat_bchw.permute(1, 0, 2, 3).reshape(c, -1)[:, ::step].double()
        if name not in acc:
            acc[name] = [
                0,
                torch.zeros(c, dtype=torch.float64, device=flat.device),
                torch.zeros((c, c), dtype=torch.float64, device=flat.device),
            ]
        acc[name][0] += flat.shape[1]
        acc[name][1] += flat.sum(1)
        acc[name][2] += flat @ flat.T

    con_lat, con_x3 = [], []
    max_ortho_cos = 0.0

    try:
        with torch.no_grad():
            for s in range(0, len(images), batch):
                x = torch.from_numpy(images[s:s + batch]).cuda().permute(0, 3, 1, 2).float() / 255.0
                model(x)
                m3 = head.input_proj[0](cap["X3"])
                m4 = head.input_proj[1](cap["F4"])
                add_cov("projS5", cap["projS5"], step=2)
                add_cov("M3", m3, step=16)
                add_cov("M4", m4, step=4)

                for idx in (14, 19):
                    st = getattr(model.model[idx], "odp_last_state", None)
                    if st is not None:
                        hf, gf = st["h_sem"].float(), st["g_perp"].float()
                        valid = (gf.norm(dim=1) > 1e-3) & (hf.norm(dim=1) > 1e-3)
                        if valid.any():
                            cs = ((gf * hf).sum(1).abs() / (gf.norm(dim=1) * hf.norm(dim=1) + 1e-8))[valid].max().item()
                            max_ortho_cos = max(max_ortho_cos, float(cs))
                        model.model[idx].odp_last_state = None

                # Local target-to-background contrast on single-target <8 px images at latP3 vs X3 (80x80)
                for b_i in range(x.shape[0]):
                    g = gt[s + b_i]
                    if len(g) != 1:
                        continue
                    sz = float(np.sqrt(g[0, 2] * g[0, 3]) * 640.0)
                    if sz >= 8.0:
                        continue
                    cx = int(np.clip(g[0, 0] * 80.0, 0, 79))
                    cy = int(np.clip(g[0, 1] * 80.0, 0, 79))
                    yy, xx = torch.meshgrid(torch.arange(80, device=x.device), torch.arange(80, device=x.device), indexing="ij")
                    d = torch.maximum((xx - cx).abs(), (yy - cy).abs())
                    pad = int(np.ceil(g[0, 2:].max() * 80.0 / 2.0))
                    ring = (d > pad + 1) & (d <= pad + 5)
                    if not ring.any():
                        continue
                    for lst, fmap in ((con_lat, cap["latP3"][b_i]), (con_x3, cap["X3"][b_i])):
                        bg = fmap[:, ring]
                        mu = bg.mean(1)
                        spread = (bg - mu[:, None]).norm(dim=0).mean().clamp_min(1e-6)
                        lst.append(float(((fmap[:, cy, cx] - mu).norm() / spread).item()))
    finally:
        for h in hooks:
            h.remove()
        for idx in (14, 19):
            if hasattr(model.model[idx], "odp_geo_up"):
                model.model[idx].odp_keep_diag = False

    out = {k: _eff_rank_from_moments(*v) for k, v in acc.items()}
    out["max_ortho_cos"] = round(max_ortho_cos, 6)
    if len(con_lat) >= 5 and len(con_x3) >= 5:
        med_lat = float(np.median(con_lat))
        med_x3 = float(np.median(con_x3))
        out["contrast_lt8_latP3"] = round(med_lat, 3)
        out["contrast_lt8_X3"] = round(med_x3, 3)
        out["contrast_lt8_ratio"] = round(med_x3 / max(med_lat, 1e-6), 4)
    return out


def _bg_total(r: dict):
    b = r.get("background")
    return None if not b else int(b["bg_seen"]) + int(b["bg_new"])


def judge_pair(control: list, candidate: list, has_rgc: bool, has_odp: bool) -> dict:
    """Registered paired judgment across seeds (val only)."""
    du = deltas(control, candidate, "ultra")
    dc = deltas(control, candidate, "coco")
    acc_ok = (
        float(np.mean(du["ap"])) >= RULES["ap"]
        and all(x > 0 for x in du["ap"])
        and float(np.mean(du["ap75"])) >= RULES["ap75"]
        and float(np.mean(du["ap50"])) >= RULES["ap50"]
    )
    coco_ok = float(np.mean(dc["ap"])) > 0 and all(x > 0 for x in dc["ap"])

    mech = {}
    if has_odp:
        ratios = [
            b["repr"]["M3"]["eff_rank"] / max(a["repr"]["M3"]["eff_rank"], 1e-6)
            for a, b in zip(control, candidate)
            if "repr" in a and "repr" in b
        ]
        mech["m3_rank_ratio"] = [round(x, 3) for x in ratios]
        mech["odp_rank_lifted"] = bool(ratios) and float(np.mean(ratios)) >= RULES["m3_rank_lift"]
        mech["odp_orthogonal"] = all(b.get("repr", {}).get("max_ortho_cos", 1.0) < 5e-3 for b in candidate)
    if has_rgc:
        bg_c = [_bg_total(a) for a in control]
        bg_t = [_bg_total(b) for b in candidate]
        if all(v is not None for v in bg_c + bg_t):
            mech["bg_fp_delta"] = [int(b - a) for a, b in zip(bg_c, bg_t)]
            mech["rgc_bg_or_ap50_improved"] = float(np.mean(mech["bg_fp_delta"])) < 0 or float(np.mean(du["ap50"])) >= 0.20

    mech_flags = [v for k, v in mech.items() if isinstance(v, bool)]
    mech_ok = all(mech_flags) if mech_flags else True
    verdict = "PASS" if (acc_ok and coco_ok and mech_ok) else ("ACCURACY ONLY" if (acc_ok and coco_ok) else "FAIL")
    return dict(delta=dict(ultra=du, coco=dc), accuracy=acc_ok, coco_agrees=coco_ok, mechanism=mech, verdict=verdict)


def judge_factorial_2x2(arms_by_short: dict) -> dict:
    """2x2 factorial analysis over {B, R, O, RO} (each a list of seed results in matching seed order)."""
    B, R, O, RO = arms_by_short["B"], arms_by_short["R"], arms_by_short["O"], arms_by_short["RO"]
    out = {
        "RGC_main (R - B)": judge_pair(B, R, has_rgc=True, has_odp=False),
        "ODP_main (O - B)": judge_pair(B, O, has_rgc=False, has_odp=True),
        "Full_co_design (RO - B)": judge_pair(B, RO, has_rgc=True, has_odp=True),
        "RGC_on_ODP (RO - O)": judge_pair(O, RO, has_rgc=True, has_odp=False),
        "ODP_on_RGC (RO - R)": judge_pair(R, RO, has_rgc=False, has_odp=True),
    }
    inter = {}
    for k in ("ap50", "ap75", "ap"):
        vals = [
            (ro["ultra"][k] - o["ultra"][k]) - (r["ultra"][k] - b["ultra"][k])
            for b, r, o, ro in zip(B, R, O, RO)
        ]
        inter[k] = round(float(np.mean(vals)), 3)
    out["interaction"] = inter

    full_ok = out["Full_co_design (RO - B)"]["accuracy"] and out["Full_co_design (RO - B)"]["coco_agrees"]
    r_ok = out["RGC_main (R - B)"]["accuracy"] and out["RGC_main (R - B)"]["coco_agrees"]
    o_ok = out["ODP_main (O - B)"]["accuracy"] and out["ODP_main (O - B)"]["coco_agrees"]
    if full_ok and np.mean(deltas(O, RO, "ultra")["ap"]) > 0 and np.mean(deltas(R, RO, "ultra")["ap"]) > 0:
        keep = "RO_RGC_ODP"
    elif o_ok and (not r_ok or np.mean(deltas(B, O, "ultra")["ap"]) >= np.mean(deltas(B, R, "ultra")["ap"])):
        keep = "O_ODP"
    elif r_ok:
        keep = "R_RGC"
    elif full_ok:
        keep = "RO_RGC_ODP"
    else:
        keep = "B_Baseline"
    out["keep"] = keep
    return out
