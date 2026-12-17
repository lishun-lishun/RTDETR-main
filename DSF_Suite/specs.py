"""D0-D7 (reports/dsf_dense_soft_foreground_design_zh.md section 5).

Every run trains 200 epochs; with lrf=1.0 the learning rate is constant after warmup, so the first 150 epochs
are the 150-epoch protocol run and `best_e150.pt` keeps the best weights within them (as in SubStride_Suite).
D0/D1 are the native R18 of the same recipe; on the same machine and code they are bit-identical to SSPC A0/A1.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml"
GENERATED = ROOT / "DSF_Suite/configs/generated"
EPOCHS = 200
SNAPSHOT = 150

DEFAULTS = dict(
    use="aux",  # aux (U0) | gate (U2) | select (U1)
    target="prps",  # prps | gauss
    kappa=0.25,  # sigma = max(kappa * box side, sigma_min)
    sigma_min=2.0,  # pixels at 640
    alpha=0.5,  # contrast floor
    lam=1.0,  # loss weight
    beta=2.0,  # quality focal exponent
    eta=0.5,  # select: weight of log p in the selection score
    hidden=64,  # branch / smoother width
    gate_form="add",  # gate: add = X3 + bg*U(D(X3)), U zero-init (chosen 2026-12-17: replace failed the +3% latency gate);
    #                   replace = X3 + gamma*bg*(Sm(X3)-X3) (originally registered, FP16 b8 +3.4%)
)


def settings(cfg):
    cfg = dict(DEFAULTS, **(cfg or {}))
    unknown = set(cfg) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown DSF keys {sorted(unknown)}")
    if (cfg["use"] not in ("aux", "gate", "select") or cfg["target"] not in ("prps", "gauss")
            or cfg["gate_form"] not in ("replace", "add")):
        raise ValueError("use must be aux/gate/select, target prps/gauss, gate_form replace/add")
    if not (cfg["kappa"] > 0 and cfg["sigma_min"] > 0 and 0 <= cfg["alpha"] <= 1 and cfg["lam"] > 0
            and cfg["beta"] >= 0 and cfg["eta"] > 0 and cfg["hidden"] >= 8):
        raise ValueError(f"Invalid DSF values {cfg}")
    for k in ("kappa", "sigma_min", "alpha", "lam", "beta", "eta"):
        cfg[k] = float(cfg[k])
    cfg["hidden"] = int(cfg["hidden"])
    return cfg


# name: dsf block (None = native R18), seed offset
EXPERIMENTS = {
    "D0_R18_Baseline": dict(dsf=None),
    "D1_R18_Baseline_Seed1": dict(dsf=None, seed=1),
    "D2_U0_Gauss": dict(dsf=dict(use="aux", target="gauss")),
    "D3_U0_PRPS": dict(dsf=dict(use="aux", target="prps")),
    "D4_U0_PRPS_Seed1": dict(dsf=dict(use="aux", target="prps"), seed=1),
    "D5_U2_Gate": dict(dsf=dict(use="gate", target="prps", gate_form="add")),
    "D6_U2_Gate_Seed1": dict(dsf=dict(use="gate", target="prps", gate_form="add"), seed=1),
    "D7_U1_Select": dict(dsf=dict(use="select", target="prps")),
}
PURPOSE = {
    "D0_R18_Baseline": "native R18",
    "D1_R18_Baseline_Seed1": "second seed of the baseline",
    "D2_U0_Gauss": "target control: Gaussian only, no contrast modulation",
    "D3_U0_PRPS": "U0: dense supervision only, zero inference cost (causal test of supervision coverage)",
    "D4_U0_PRPS_Seed1": "second seed of U0",
    "D5_U2_Gate": "main: dense supervision + background-gated low-rank correction on X3 (gate_form=add)",
    "D6_U2_Gate_Seed1": "second seed of U2",
    "D7_U1_Select": "foreground-weighted top-k query selection",
}
PAIR = {"D4_U0_PRPS_Seed1": "D1_R18_Baseline_Seed1", "D6_U2_Gate_Seed1": "D1_R18_Baseline_Seed1"}  # others vs D0
BASELINES = ("D0_R18_Baseline", "D1_R18_Baseline_Seed1")


def resolve(token):
    token = token.strip()
    for name in EXPERIMENTS:
        if token == name or token == name.split("_", 1)[0]:
            return name
    raise KeyError(f"Unknown experiment {token}; choose from {list(EXPERIMENTS)}")
