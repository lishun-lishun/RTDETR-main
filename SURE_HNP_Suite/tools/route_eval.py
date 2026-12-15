"""Run validation interventions on a trusted local detector. No test-set access."""

import argparse
import json
import os
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from UAV_Geometry_8Backbones_Suite.runtime import bind_gpu, dataset_config, write_data


def evaluate(weights, data, folder, mode, seed, batch, workers, save_predictions, device, proxy=False):
    import torch

    from SURE_HNP_Suite.diagnostics import save_batch
    from SURE_HNP_Suite.modules.sure_core import MODES, SureHNP, set_route
    from ultralytics.models.rtdetr.val import RTDETRValidator
    from ultralytics.nn.tasks import attempt_load_one_weight

    class RouteValidator(RTDETRValidator):
        def init_metrics(self, model):
            super().init_metrics(model)
            if self.nc != 1:
                raise ValueError("Expected a single detection class")
            taps = [t for t in model.modules() if isinstance(t, SureHNP)]
            if len(taps) > 1 or (not taps and mode != "learned"):
                raise ValueError("Expected exactly one HNP for intervention")
            self.calls = self.visited = 0
            self.modes = [0.0] * 4
            self.spatial = [0.0] * 4
            self.gate_means = [0.0] * 2
            self.gate_spatial = [0.0] * 2
            self.gate_spatial_var = [0.0] * 2
            self.gate_image_second = [0.0] * 2
            self.hook = None
            if proxy and (not taps or taps[0].probe is None or not settings):
                raise ValueError("--proxy requires an unstripped E2–E13 checkpoint with a probe")
            if taps:
                # Work on the actual, fused AutoBackend and exclude its warmup forward.
                set_route(model, None if mode == "learned" else mode, record=True)
                torch.manual_seed(seed)

                def observe(t, inputs, output):
                    stats = t.last_stats
                    if proxy:
                        self.captured = (t, inputs[0].detach())
                    if t.training or stats["intervention"] != mode or t.cache is not None:
                        raise RuntimeError("Intervention not active in the validation forward")
                    n = len(output)
                    self.calls += 1
                    self.visited += n
                    for i in range(4):
                        self.modes[i] += n * stats["mode_mean"][i]
                        self.spatial[i] += n * stats["spatial_std"][i]
                    for i, key in enumerate(("near_mean", "far_mean")):
                        self.gate_means[i] += n * stats[key]
                        self.gate_spatial[i] += n * stats["gate_spatial_std"][i]
                        self.gate_spatial_var[i] += n * stats["gate_spatial_var"][i]
                        self.gate_image_second[i] += n * stats["gate_image_second"][i]

                self.hook = taps[0].register_forward_hook(observe)

        def update_metrics(self, preds, batch):
            super().update_metrics(preds, batch)
            if save_predictions:
                extra = None
                if proxy:
                    from SURE_HNP_Suite.proxy import probe_rows

                    tap, x = self.captured
                    self.captured = None
                    extra = probe_rows(tap, x, batch, settings)
                save_batch(folder / "predictions.jsonl", batch, preds, extra)

    torch.manual_seed(seed)
    model, ckpt = attempt_load_one_weight(str(weights), device=torch.device("cpu"))
    settings = model.yaml.get("sure_hnp")
    if device == "cpu":
        device = torch.device("cpu")
    del ckpt
    val = RouteValidator(
        args=dict(
            model=str(weights),
            data=str(data),
            split="val",
            imgsz=640,
            batch=batch,
            workers=workers,
            device=device,
            plots=False,
            verbose=False,
            half=False,
            save_json=False,
            max_det=300,
            mode="val",
        ),
        save_dir=folder,
    )
    try:
        stats = val(model=model)
    finally:
        if getattr(val, "hook", None) is not None:
            val.hook.remove()
        set_route(model)
    if val.seen == 0:
        raise RuntimeError("Empty validation split")
    result = dict(
        mode=mode,
        seed=seed,
        images=val.seen,
        instances=int(val.nt_per_class.sum()),
        native={k: float(v) for k, v in stats.items()},
        verified_forwards=val.calls,
    )
    ap = val.metrics.box.all_ap
    result["ap_by_iou"] = {str(50 + 5 * i): float(ap[:, i].mean()) if len(ap) else 0.0 for i in range(10)}
    if val.hook is not None:
        if val.visited != val.seen:
            raise RuntimeError("Validator bypassed the selected route")
        result["mode_mean"] = [x / val.visited for x in val.modes]
        result["mean_spatial_std"] = [x / val.visited for x in val.spatial]
        result["gate_mean"] = [x / val.visited for x in val.gate_means]
        result["gate_spatial_std"] = [x / val.visited for x in val.gate_spatial]
        result["gate_spatial_var"] = [x / val.visited for x in val.gate_spatial_var]
        result["gate_image_var"] = [
            max(0.0, moment / val.visited - mean**2)
            for moment, mean in zip(val.gate_image_second, result["gate_mean"])
        ]
        if mode in MODES and result["gate_mean"] != [float(bit) for bit in mode]:
            raise RuntimeError(f"Expected fixed gates {mode}, got {result['gate_mean']}")
        if mode in MODES and result["mode_mean"][MODES.index(mode)] != 1.0:
            raise RuntimeError(f"Fixed intervention failed {mode}")
        if mode == "mean" and max(result["mean_spatial_std"]) > 1e-6:
            raise RuntimeError("Spatial average still varies across locations")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=ROOT)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--data", type=Path, default=ROOT / "dataset/DUT-Anti-UAV.yaml")
    p.add_argument("--device", default="0")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--shuffle-seeds", default="0,1,2")
    p.add_argument("--modes", default="learned,00,10,01,11,mean,shuffle")
    p.add_argument("--out", type=Path, default=Path("sure_route_val.json"))
    p.add_argument("--coco", action="store_true", help="Additional COCO evaluation for the learned mode")
    p.add_argument(
        "--proxy",
        action="store_true",
        help="Compare val probe q with four fixed modes. Requires an unstripped E2–E13 model.",
    )
    p.add_argument(
        "--save-all",
        action="store_true",
        help="Save all interventions, otherwise save learned predictions only",
    )
    a = p.parse_args()
    if not a.weights.is_file() or a.repo.resolve() != ROOT:
        p.error("Expected existing local checkpoint and current checkout")
    modes = a.modes.split(",")
    seeds = [int(s) for s in a.shuffle_seeds.split(",")]
    if (
        len(set(modes)) != len(modes)
        or len(set(seeds)) != len(seeds)
        or not set(modes) <= {"learned", "00", "10", "01", "11", "mean", "shuffle"}
    ):
        p.error("Repeated or invalid modes / seeds")
    fixed = {"learned", "00", "10", "01", "11"}
    if a.proxy and not fixed.issubset(modes):
        p.error("--proxy requires learned,00,10,01,11")
    if a.out.exists():
        raise FileExistsError(a.out)
    if a.device != "cpu":
        bind_gpu(a.device)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".yolo"))
    from SURE_HNP_Suite.diagnostics import diagnostics

    project = a.out.resolve().with_suffix(".runs")
    project.mkdir(parents=True, exist_ok=False)
    config = dataset_config(a.data.stem, a.data, required=("val",))
    config.pop("test", None)
    data = write_data(config, project / "_data")
    res = dict(weights=str(a.weights.resolve()), split="val", data=config["val"], results={})
    for mode in modes:
        for seed in seeds if mode == "shuffle" else [a.seed]:
            key = f"shuffle_{seed}" if mode == "shuffle" else mode
            save = a.save_all or mode == "learned" or (a.proxy and mode in fixed)
            row = evaluate(
                a.weights,
                data,
                project / key,
                mode,
                seed,
                a.batch,
                a.workers,
                save,
                "cpu" if a.device == "cpu" else "",
                proxy=a.proxy and mode == "learned",
            )
            if save:
                row["diagnostics"] = diagnostics(
                    project / key / "predictions.jsonl", coco=a.coco and mode == "learned"
                )
            res["results"][key] = row
            print(key, row["native"], row.get("mode_mean"), flush=True)
    if a.proxy:
        from SURE_HNP_Suite.proxy import compare_proxy

        res["proxy"] = compare_proxy(project)
    if "shuffle" in modes:
        res["shuffle_summary"] = {}
        for metric in res["results"][f"shuffle_{seeds[0]}"]["native"]:
            vals = [res["results"][f"shuffle_{seed}"]["native"][metric] for seed in seeds]
            res["shuffle_summary"][metric] = dict(
                mean=statistics.mean(vals), std=statistics.stdev(vals) if len(vals) > 1 else None
            )
    with a.out.open("x", encoding="utf-8") as f:
        json.dump(res, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
