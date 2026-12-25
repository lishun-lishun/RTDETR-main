"""Resume interrupted BalanceConv runs in place.

python BalanceConv_Suite/tools/resume.py                      only check: where did every run stop
python BalanceConv_Suite/tools/resume.py 4:B_s9,4:QG_s9,...   resume, GPU:experiment, at most two per GPU

Weights, EMA, AdamW state, best fitness and epoch come from last.pt (best.pt if the restart damaged last.pt).
The random stream is not in a checkpoint, it is seeded again from the seed and the epoch."""
import json, os, shutil, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from BalanceConv_Suite.specs import EPOCHS, EXPERIMENTS, SNAPSHOT, resolve, run_name

PROJECT = Path(os.environ.get("PROJECT", ROOT / "runs/BalanceConv/round_main")).resolve()


def checkpoint(exp):
    import torch
    run = PROJECT / run_name(exp)
    for path in (run / "weights/last.pt", run / "weights/best.pt"):
        try:
            c = torch.load(path, map_location="cpu", weights_only=False)
        except Exception as e:
            print(f"[WARN] {run.name}: cannot read {path.name} ({type(e).__name__})", flush=True)
            continue
        if c["epoch"] == -1 and path.name == "last.pt":
            return run, path, c, EPOCHS
        if c["epoch"] < 0 or not c.get("optimizer") or c.get("ema") is None or Path(c["train_args"]["save_dir"]).resolve() != run:
            raise RuntimeError(f"{path} is not a resumable checkpoint of {run}")
        return run, path, c, c["epoch"] + 1
    raise RuntimeError(f"{run}: no readable checkpoint")


def worker(exp):
    from UAV_Geometry_8Backbones_Suite.runtime import bind_gpu, cuda_fp32
    gpu = bind_gpu(os.environ["CUDA_VISIBLE_DEVICES"])
    import torch
    from BalanceConv_Suite.tools.train_one import check_runtime
    from UAV_Geometry_8Backbones_Suite.train_single_exp import run_lock
    from UAV_Scratch_8_Suite.train_single_exp import recipe
    from ultralytics.models.rtdetr.train import RTDETRTrainer
    from ultralytics.utils.torch_utils import init_seeds, strip_optimizer
    cuda_fp32()
    with run_lock(PROJECT, run_name(exp)):
        run, path, ckpt, done = checkpoint(exp)
        if done >= EPOCHS:
            return print(f"[DONE] {run.name} is already finished", flush=True)
        audit, table, args, snap = run / "recipe_check.json", run / "results.csv", run / "args.yaml", run / f"weights/best_e{SNAPSHOT}.pt"
        state, args_text = json.loads(audit.read_text()), args.read_text()
        cfg = state["structure"]
        if getattr(ckpt["model"], "balance_cfg", None) != cfg or (cfg is None) != (EXPERIMENTS[exp]["cfg"] is None):
            raise RuntimeError("The checkpoint has another structure")
        rows = ckpt["train_results"]  # the table up to this checkpoint
        if rows["epoch"] != list(range(1, done + 1)):
            raise RuntimeError("Unexpected epochs in the checkpoint")
        line = lambda form, v: (form * len(rows) % tuple(v)).rstrip(",") + "\n"
        text = line("%23s,", rows) + "".join(line("%23.5g,", v) for v in zip(*rows.values()))
        if table.read_bytes() != text.encode():
            shutil.copyfile(table, table.with_name(f"results.csv.bak_{done}"))
            table.write_text(text)
            print(f"[TABLE] results.csv set back to epoch {done}, the old one is kept as results.csv.bak_{done}", flush=True)
        if done >= SNAPSHOT and not snap.exists():
            shutil.copyfile(run / "weights/best.pt", snap)
            strip_optimizer(snap)

        class Trainer(RTDETRTrainer):
            def setup_model(self):
                self.model, self.balance_cfg, self.initial_hash = ckpt["model"].float(), cfg, state["initial_sha256"]
                return ckpt

            def build_dataset(self, img_path, mode="val", batch=None):
                with run_lock(PROJECT, f"labels-{mode}", wait=True):
                    return super().build_dataset(img_path, mode, batch)

        trainer = Trainer(overrides=dict(resume=str(path)))
        args.write_text(args_text)  # the trainer has just replaced the model name in it
        if trainer.save_dir.resolve() != run:
            raise RuntimeError(trainer.save_dir)

        def start(t):
            if t.start_epoch != done or t.ema.updates != ckpt["updates"]:
                raise RuntimeError(f"Resumed at epoch {t.start_epoch}, expected {done}")
            t.start_epoch = 0  # check_runtime was written for epoch 0
            check_runtime(t, dict(recipe(), epochs=EPOCHS, seed=EXPERIMENTS[exp]["seed"], workers=4, imgsz=640), run, cfg)
            t.start_epoch = done
            init_seeds(t.args.seed + 1 + 1000 * done, deterministic=True)
            t.train_loader.generator.manual_seed(6148914691236517205 + 1000 * done)
            t.train_loader.reset()
            if cfg:
                t.model.model[0].conv.gain_seed += 1000 * done
            state.setdefault("resumed_after_epoch", []).append(done)
            state.update(completed=False)
            audit.write_text(json.dumps(state, indent=2))
            steps = {int(s["step"]) for s in t.optimizer.state.values()}
            print(f"[RESUME] {run.name} GPU={gpu} next epoch {done + 1}/{EPOCHS} from {path.name}, optimizer steps {steps}, "
                  f"EMA updates {t.ema.updates}, lr {sorted({g['lr'] for g in t.optimizer.param_groups})}, best {t.best_fitness:.4f}", flush=True)

        def fit_end(t):
            if t.epoch + 1 == SNAPSHOT and not snap.exists():
                shutil.copyfile(run / "weights/best.pt", snap)
                strip_optimizer(snap)

        trainer.add_callback("on_pretrain_routine_end", start)
        trainer.add_callback("on_fit_epoch_end", fit_end)
        trainer.train()
        if [int(s.split(",")[0]) for s in table.read_text().splitlines()[1:]] != list(range(1, EPOCHS + 1)):
            raise RuntimeError("Invalid results.csv")
        for f in (run / "weights/best.pt", run / "weights/last.pt", snap):
            c = torch.load(f, map_location="cpu", weights_only=False)
            if getattr(c.get("ema") or c["model"], "balance_cfg", None) != cfg:
                raise RuntimeError(f"{f} has another structure")
        state.update(completed=True)
        audit.write_text(json.dumps(state, indent=2))
        print(f"[VERIFIED] {run}", flush=True)


def main():
    if sys.argv[1:2] == ["--one"]:
        return worker(sys.argv[2])
    plan = [(j.split(":")[0], resolve(j.split(":")[1])) for j in sys.argv[1].split(",")] if sys.argv[1:] else []
    if len({e for _, e in plan}) < len(plan) or any(sum(g == h for h, _ in plan) > 2 for g, _ in plan):
        raise SystemExit("A run is listed twice, or a GPU has more than two runs")
    for e in [e for _, e in plan] or [e for e in EXPERIMENTS if (PROJECT / run_name(e)).is_dir()]:
        _, path, c, done = checkpoint(e)
        best = "" if done >= EPOCHS else f", {path.name}, best fitness {c['best_fitness']:.4f}"
        print(f"[{'FINISHED' if done >= EPOCHS else 'STOPPED'}] {e}: {done}/{EPOCHS} epochs{best}", flush=True)
    if not plan:
        return
    log = PROJECT / "_logs" / time.strftime("resume_%m%d_%H%M%S")
    log.mkdir(parents=True)
    env = dict(os.environ, PYTHONHASHSEED="0", CUBLAS_WORKSPACE_CONFIG=":4096:8", NVIDIA_TF32_OVERRIDE="0", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
    jobs = []
    for g, e in plan:
        out = log / f"{e}.log"
        p = subprocess.Popen([sys.executable, "-u", __file__, "--one", e], env=dict(env, CUDA_VISIBLE_DEVICES=g), stdout=out.open("w"), stderr=subprocess.STDOUT)
        print(f"[START] {e} GPU={g} PID={p.pid} log={out}", flush=True)
        jobs.append((e, p))
        time.sleep(20)
    for e, p in jobs:
        print(f"[{'DONE' if p.wait() == 0 else 'FAILED'}] {e}", flush=True)


if __name__ == "__main__":
    main()
