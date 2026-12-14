"""Each torchrun rank imports the same official trainer, network, matcher and loss."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

from official import MODEL, REV, activate, train_kwargs


def run(work, smoke=False, local_test=False):
    rank = int(os.environ.get("LOCAL_RANK", -1))
    if not local_test and (rank not in (0, 1) or os.environ.get("WORLD_SIZE") != "2"
                    or int(os.environ["RANK"]) != rank):
        raise RuntimeError("Launch via train_uavdetr.py, single node and exactly two ranks")
    detector = activate(work, rank)
    import torch
    from torch import distributed as dist
    from ultralytics.utils import DEFAULT_CFG_DICT

    mask = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not local_test:
        if len(mask.split(",")) != 2 or torch.cuda.device_count() != 2 or not dist.is_nccl_available():
            raise RuntimeError(f"Expected a two-GPU mask and NCCL, got {mask!r}")
        torch.cuda.set_device(rank)
    args = train_kwargs()
    args.update(data=str(work / "data.yaml"), project=str(work), name="train",
                device="" if local_test else mask)
    if smoke:
        args["epochs"] = 1
    if local_test:
        # Only used by the small, local integration test.
        if not smoke:
            raise RuntimeError("Production training requires two CUDA devices")
        args.update(workers=0, imgsz=128, batch=2)

    def audit(t):
        import ultralytics
        from torch.nn.parallel import DistributedDataParallel
        from torch.utils.data.distributed import DistributedSampler

        model = t.model if local_test else t.model.module
        effective = vars(t.args)
        expected = {**DEFAULT_CFG_DICT, **args, "nbs": args["batch"]}
        # The trainer materializes model, paths and derived flags during setup.
        keys = ("epochs", "batch", "imgsz", "patience", "cache", "workers", "optimizer", "seed",
                "lr0", "lrf", "warmup_epochs", "warmup_bias_lr", "warmup_momentum", "cos_lr", "amp",
                "pretrained", "momentum", "weight_decay", "nbs", "deterministic", "max_det", "resume",
                "hsv_h", "hsv_s", "hsv_v", "degrees", "translate", "scale", "shear", "perspective",
                "flipud", "fliplr", "mosaic", "close_mosaic", "mixup", "copy_paste")
        diff = {k: (effective[k], expected[k]) for k in keys if effective[k] != expected[k]}
        criterion = model.init_criterion()
        if (diff or t.start_epoch or t.accumulate != 1 or t.amp or t.save_dir != work / "train"
                or not isinstance(t.optimizer, torch.optim.AdamW)
                or not criterion.nwd_loss or criterion.iou_ratio != 0.5
                or model.model[-1].f != [16, 18, 20, 22]):
            raise RuntimeError(f"Unexpected official training configuration: {diff}")
        if not local_test and not (isinstance(t.model, DistributedDataParallel) and dist.get_world_size() == 2
                            and isinstance(t.train_loader.sampler, DistributedSampler)
                            and t.train_loader.sampler.rank == rank and t.train_loader.batch_size == 8
                            and torch.cuda.current_device() == rank and t.device.index == rank
                            and os.environ["CUDA_VISIBLE_DEVICES"] == mask):
            raise RuntimeError("DDP binding or batch size mismatch")
        info = dict(commit=REV, package=ultralytics.__file__, rank=rank, devices=mask,
                    per_rank_batch=t.train_loader.batch_size, accumulate=t.accumulate,
                    params=sum(p.numel() for p in model.parameters()), args={k: effective[k] for k in keys})
        (work / f"rank{rank}.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        print(f"[READY] rank={rank} device={t.device} mask={mask} local_batch={t.train_loader.batch_size} "
              f"global_batch={t.batch_size} epochs={t.epochs} accumulate={t.accumulate}", flush=True)

    try:
        model = detector(str(MODEL))
        model.add_callback("on_pretrain_routine_end", audit)
        model.train(**args)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve(), "--smoke" in sys.argv, "--test-local" in sys.argv)
