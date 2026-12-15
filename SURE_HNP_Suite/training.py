"""Model construction and accounting for the SURE ablation. No external initialization."""

import json
from collections import Counter
from pathlib import Path

from .tools.generate import GENERATED, SPECS, materialize


def config_path(exp):
    matches = [key for key in SPECS if exp in (key, key.split("_")[0])]
    if len(matches) != 1:
        raise ValueError(f"Unknown experiment {exp}")
    return GENERATED / f"{matches[0]}.yaml"


def paired_model(path, seed=0):
    """Copy only new, untrained R18 state. Keep the RNG after building E0 for every trial."""
    import torch

    from UAV_Scratch_8_Suite.model import digest
    from ultralytics.nn.tasks import RTDETRDetectionModel

    from .modules.sure_core import SureTap

    path = Path(path).resolve()
    if path != config_path(path.stem) or path.stem not in materialize(check=True):
        raise ValueError(f"Expected an audited experiment file, got {path}")
    torch.random.default_generator.manual_seed(seed)
    ref = RTDETRDetectionModel(str(config_path("E0")), nc=1, verbose=False)
    native_hash = digest(ref.model)
    if path == config_path("E0"):
        return ref, native_hash
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = RTDETRDetectionModel(str(path), nc=1, verbose=False)
    if (
        len(model.model) != 28
        or not isinstance(model.model[6], SureTap)
        or model.model[18].f != 6
        or model.model[7].f != -1
        or model.model[-1].f != [20, 23, 26]
        or not {6, 20, 23, 26}.issubset(model.save)
    ):
        raise RuntimeError("Invalid P3 / decoder routing")
    native = torch.nn.ModuleList([m for i, m in enumerate(model.model) if i != 6])
    for src, dst in zip(ref.model, native):
        if type(src) != type(dst):
            raise RuntimeError(f"Different module at native index {src.i}")
        dst.load_state_dict(src.state_dict(), strict=True)
    if digest(native) != native_hash:
        raise RuntimeError("Native R18 initialization mismatch")
    return model, native_hash


class EpochMetrics:
    """Use image, sampled point, group and size denominators, including a short last batch."""

    def __init__(self):
        self.counts = Counter()
        self.sums = {}
        self.weights = Counter()
        self.bins = {}

    def add(self, metrics):
        counts = ("images", "n_pos", "n_neg", "n_geo")
        self.counts.update({key: metrics[key] for key in counts})
        self.counts["batches"] += 1
        for key, val in metrics.items():
            if key in counts or key == "route_by_size" or val is None:
                continue
            n = metrics["images"]
            if key.startswith("mug_") or key in (
                "utility_gap",
                "utility_q_mean",
                "utility_entropy",
                "confidence",
                "active_frac",
                "kl",
            ):
                n = metrics["n_pos"] + metrics["n_neg"]
            elif key == "route_positive":
                n = metrics["n_pos"]
            elif key == "route_negative":
                n = metrics["n_neg"]
            elif key in ("scale_mae_log2", "probe_geo", "scale"):
                n = metrics["n_geo"]
            if not n:
                continue
            if isinstance(val, list):
                prev = self.sums.setdefault(key, [0.0] * len(val))
                self.sums[key] = [v * n + s for v, s in zip(val, prev)]
            else:
                self.sums[key] = self.sums.get(key, 0.0) + n * val
            self.weights[key] += n
        for label, row in metrics.get("route_by_size", {}).items():
            bin_totals = self.bins.setdefault(label, Counter())
            n = row["count"]
            bin_totals.update(count=n, near=n * row["near"], far=n * row["far"])

    def summary(self):
        result = dict(self.counts)
        for key, s in self.sums.items():
            n = self.weights[key]
            result[key] = [x / n for x in s] if isinstance(s, list) else s / n
        if "p_mean" in result:
            second = result.pop("p_image_second")
            result["p_image_var"] = [max(0.0, s - m * m) for s, m in zip(second, result["p_mean"])]
            result["route_by_size"] = {
                name: dict(count=t["count"], near=t["near"] / t["count"], far=t["far"] / t["count"])
                for name, t in self.bins.items()
            }
            for group in ("positive", "negative"):
                p = result.get("route_" + group)
                if p is not None:
                    result["gates_" + group] = dict(near=p[1] + p[3], far=p[2] + p[3])
        if "gate_mean" in result:
            second = result.pop("gate_image_second")
            result["gate_image_var"] = [max(0.0, s - m * m) for s, m in zip(second, result["gate_mean"])]
        if result.get("native"):
            result["aux_over_native"] = result["auxiliary"] / result["native"]
        return result


def attach_metrics(trainer):
    from .modules.sure_core import set_epoch

    def begin(t):
        set_epoch(t.model, t.epoch)
        t.sure_epoch = EpochMetrics()

    def collect(t):
        model = getattr(t.model, "module", t.model)
        if model.yaml.get("sure_hnp"):
            t.sure_epoch.add(model.sure_last_metrics)
            del model.sure_last_metrics

    def finish(t):
        if t.sure_epoch.counts:
            row = dict(epoch=t.epoch + 1, **t.sure_epoch.summary())
            line = json.dumps(row, allow_nan=False)
            with (t.save_dir / "sure_metrics.jsonl").open("a", encoding="utf-8") as f:
                f.write(line + "\n")
            print(f"SURE_EPOCH {line}", flush=True)

    trainer.add_callback("on_train_epoch_start", begin)
    trainer.add_callback("on_train_batch_end", collect)
    trainer.add_callback("on_train_epoch_end", finish)
