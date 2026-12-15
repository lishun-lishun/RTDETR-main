"""Full-network checks on synthetic batches. No dataset or checkpoint downloads."""

import argparse
import copy
import gc
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".yolo"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".yolo"))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch

from SURE_HNP_Suite.modules.sure_core import SureTap, strip_aux
from SURE_HNP_Suite.tools.generate import SPECS
from SURE_HNP_Suite.training import config_path, paired_model


def flat(y):
    if isinstance(y, torch.Tensor):
        yield y
    elif isinstance(y, (list, tuple, dict)):
        for item in y.values() if isinstance(y, dict) else y:
            yield from flat(item)


def compare(y, z):
    yy, zz = list(flat(y)), list(flat(z))
    assert yy and len(yy) == len(zz)
    for a, b in zip(yy, zz):
        assert torch.isfinite(a).all()
        torch.testing.assert_close(a, b, atol=0, rtol=0)


def batch(x, epoch, empty=False):
    # First pair shares a cell even at 640. One touching boundary, medium and large objects.
    boxes = [
        [0.5, 0.5, 0.01, 0.01],
        [0.501, 0.501, 0.02, 0.02],
        [0.01, 0.02, 0.02, 0.04],
        [0.72, 0.68, 0.08, 0.09],
        [0.3, 0.27, 0.33, 0.23],
    ]
    return {
        "img": x,
        "bboxes": x.new_tensor([] if empty else boxes).reshape(-1, 4),
        "batch_idx": torch.tensor([] if empty else [0, 0, 0, 1, 1], device=x.device, dtype=torch.long),
        "cls": x.new_zeros((0 if empty else len(boxes), 1)),
        "epoch": epoch,
    }


def check_backward(model, x, amp):
    tap = next((t for t in model.modules() if isinstance(t, SureTap)), None)
    model.train()
    # Only step the new module on this disposable synthetic model. The real trainer steps all groups.
    opt = torch.optim.AdamW(tap.parameters(), lr=1e-4, weight_decay=0.0) if tap else None
    log = []
    for epoch, empty in ((0, False), (10, False), (19, False), (20, True)):
        model.zero_grad(set_to_none=True)
        with torch.autocast(device_type=x.device.type, enabled=amp):
            loss, items = model(batch(x, epoch, empty))
        assert torch.isfinite(loss) and items.shape == (3,) and torch.isfinite(items).all()
        loss.backward()
        bad = [
            name for name, p in model.named_parameters() if p.grad is not None and not p.grad.isfinite().all()
        ]
        if bad:
            raise AssertionError(f"Non-finite gradients: {bad}")
        row = {"epoch_index": epoch, "empty": empty, "loss": loss.item()}
        if tap:
            assert tap.cache is None and not tap.capture and tap.epoch == epoch
            assert model.sure_last_metrics["n_geo"] == (0 if empty else 3)
            assert model.sure_last_metrics["n_pos"] == (0 if empty else 4)
            snapshot = {n: p.detach().clone() for n, p in tap.named_parameters()}
            norms = {n: p.grad.norm().item() for n, p in tap.named_parameters() if p.grad is not None}
            assert len(norms) == len(snapshot)
            opt.step()
            changes = {
                n: float((p.detach() - snapshot[n]).norm() / snapshot[n].norm().clamp_min(1e-12))
                if snapshot[n].norm() > 0
                else None
                for n, p in tap.named_parameters()
            }
            row.update(metrics=model.sure_last_metrics, gradient_norm=norms, relative_update=changes)
        log.append(row)
    if tap:
        dead = [n for n in snapshot if max(row["gradient_norm"][n] for row in log[:3]) == 0.0]
        if dead:
            raise AssertionError(f"SURE parameters without nonzero gradients: {dead}")
    return log


def run(a, name):
    from ultralytics.utils.torch_utils import ModelEMA

    torch.manual_seed(0)
    m, sha = paired_model(config_path(name))
    m = m.to(a.device).eval()
    x = torch.rand(2, 3, a.size, a.size, device=a.device)
    row = dict(name=name, initial_native_sha256=sha, params=sum(p.numel() for p in m.parameters()))
    with torch.no_grad():
        # Exercise the same deepcopy as the trainer. Compare all tensors, not just decoded boxes.
        ema = ModelEMA(m)
        ema.update(m)
        source = ema.ema.eval()
        y = source(x)
        assert y[0].shape == (2, 300, 5) and y[0].isfinite().all()
        validated = source.loss(batch(x, 0), y)
        assert torch.isfinite(validated[0]) and validated[1].shape == (3,)
        assert all(t.cache is None and not t.capture for t in source.modules() if isinstance(t, SureTap))
        deploy = strip_aux(copy.deepcopy(source))
        compare(y, deploy(x))
        row["strip_params"] = sum(p.numel() for p in deploy.parameters())
        row["ema_strip_identical"] = True
        del deploy, source, ema, y
    if a.backward:
        row["steps"] = check_backward(m, x, a.amp)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=ROOT)
    p.add_argument("--device", default="cpu")
    p.add_argument("--size", type=int, choices=(128, 640), default=128)
    p.add_argument("--only", default=",".join(e.split("_")[0] for e in SPECS))
    p.add_argument("--backward", action="store_true")
    p.add_argument("--amp", action="store_true", help="Additional diagnostic only, training stays FP32")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.repo.resolve() != ROOT:
        p.error("Run this tool from its own checkout")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    rows = []
    for name in a.only.split(","):
        row = run(a, name)
        if rows:
            assert row["initial_native_sha256"] == rows[0]["initial_native_sha256"]
        rows.append(row)
        print(
            f"PASS {name} size={a.size} amp={a.amp} strip={row['params']}->{row['strip_params']}", flush=True
        )
        if a.out:
            a.out.parent.mkdir(parents=True, exist_ok=True)
            a.out.write_text(
                json.dumps(
                    dict(size=a.size, amp=a.amp, device=a.device, torch=str(torch.__version__), models=rows),
                    indent=2,
                    allow_nan=False,
                ),
                encoding="utf-8",
            )
        gc.collect()


if __name__ == "__main__":
    main()
