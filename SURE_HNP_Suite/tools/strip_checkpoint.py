"""Make a separate, inference-only copy of a trusted local SURE checkpoint."""

import argparse
import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=ROOT)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.repo.resolve() != ROOT or not a.weights.is_file() or a.out.exists() or a.out.suffix != ".pt":
        p.error("Expected a trusted local checkpoint, current checkout and a new .pt output")
    import torch

    from SURE_HNP_Suite.modules.sure_core import SureTap, strip_aux
    from SURE_HNP_Suite.tools.host_smoke import compare
    from ultralytics.nn.tasks import attempt_load_one_weight

    model, ckpt = attempt_load_one_weight(str(a.weights), device=torch.device("cpu"))
    if not model.yaml.get("sure_hnp") or sum(isinstance(m, SureTap) for m in model.modules()) != 1:
        raise ValueError("Expected an unstripped SURE detector")
    deploy = strip_aux(copy.deepcopy(model)).eval().requires_grad_(False)
    if hasattr(deploy, "criterion"):
        del deploy.criterion
    with torch.inference_mode():
        x = torch.rand(1, 3, 640, 640, generator=torch.Generator().manual_seed(7))
        before = model(x)
        compare(before, deploy(x))
        a.out.parent.mkdir(parents=True, exist_ok=True)
        with a.out.open("xb") as f:
            torch.save(
                dict(model=deploy, ema=None, optimizer=None, epoch=-1, train_args=ckpt.get("train_args", {})),
                f,
            )
        reloaded, _ = attempt_load_one_weight(str(a.out), device=torch.device("cpu"))
        compare(before, reloaded(x))
    print(
        "All outputs identical after stripping and reloading. Removed parameters:",
        sum(p.numel() for p in model.parameters()) - sum(p.numel() for p in reloaded.parameters()),
    )


if __name__ == "__main__":
    main()
