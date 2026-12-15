"""Run one experiment with explicit scratch protocol (locked to anti_detr_default.yaml). Invoke from repository root."""
import argparse
import json
import random
import sys
from pathlib import Path


def main():
    P = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser()
    p.add_argument('--repo', default=str(P.parent))
    p.add_argument('--model', required=True)
    p.add_argument('--data', required=True)
    p.add_argument('--project', required=True)
    p.add_argument('--epochs', type=int, default=150)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--lr0', type=float, default=1e-4)
    p.add_argument('--patience', type=int, default=0)
    p.add_argument('--amp', action='store_true')
    a = p.parse_args()
    sys.path.insert(0, str(Path(a.repo).resolve()))

    import numpy as np
    import torch
    from ultralytics import RTDETR
    from ultralytics.nn.modules.cdg_core import set_epoch

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if not torch.cuda.is_available():
        raise SystemExit('CUDA required for full training')

    model = RTDETR(str(Path(a.model).resolve()))

    def on_epoch(trainer):
        set_epoch(trainer.model, trainer.epoch)

    def on_epoch_end(trainer):
        m = getattr(trainer.model, 'module', trainer.model)
        metrics = getattr(m, 'cdg_last_metrics', None)
        if metrics:
            print('CDG_AUX_LAST_BATCH', trainer.epoch, json.dumps({k: float(v) for k, v in metrics.items()}), flush=True)

    model.add_callback('on_train_epoch_start', on_epoch)
    model.add_callback('on_train_epoch_end', on_epoch_end)
    model.train(
        data=str(Path(a.data).resolve()),
        imgsz=640,
        epochs=a.epochs,
        batch=a.batch,
        workers=a.workers,
        cache=False,
        seed=a.seed,
        device=0,
        optimizer='AdamW',
        lr0=a.lr0,
        lrf=1.0,
        momentum=0.9,
        weight_decay=0.0001,
        warmup_epochs=2000,
        warmup_momentum=0.8,
        warmup_bias_lr=0.0,
        cos_lr=False,
        mosaic=0.0,
        close_mosaic=0,
        mixup=0.0,
        copy_paste=0.0,
        max_det=300,
        patience=a.patience,
        pretrained=False,
        resume=False,
        amp=a.amp,
        deterministic=True,
        project=a.project,
        name=Path(a.model).stem + f'_seed{a.seed}_e{a.epochs}',
        exist_ok=False,
        plots=True,
    )


if __name__ == '__main__':
    main()
