"""Check the pinned graph and real loss, optionally with two local Gloo ranks."""
import argparse
import os
import socket
from datetime import timedelta
from pathlib import Path
import tempfile

from official import MODEL, REV, activate, prepare


def check(rank, directory, rendezvous=None):
    work = Path(directory)
    gloo = bool(rendezvous)
    activate(work, rank)
    import torch
    import torch.distributed as dist
    from ultralytics.nn.tasks import RTDETRDetectionModel
    from ultralytics.utils import DEFAULT_CFG_DICT

    torch.set_num_threads(2)
    torch.manual_seed(0)
    expected = dict(optimizer="AdamW", lr0=0.0001, lrf=1., amp=False, pretrained=True,
                    momentum=0.9, weight_decay=0.0001, warmup_epochs=2000, warmup_bias_lr=0.1,
                    cos_lr=False, mosaic=0., close_mosaic=0, mixup=0., seed=0, deterministic=True)
    for k, v in expected.items():
        if DEFAULT_CFG_DICT[k] != v:
            raise ValueError(f"Official default mismatch: {k}")
    m = RTDETRDetectionModel(str(MODEL), nc=1, verbose=False)
    m.nc = 1  # set_model_attributes in the official trainer
    assert m.model[-1].f == [16, 18, 20, 22]
    assert type(m.model[9]).__name__ == "TransformerEncoderLayer_SWSA"
    assert sum(type(x).__name__ == "BasicBlock_WTConv" for x in m.modules()) == 8
    assert sum(type(x).__name__ == "SBA" for x in m.modules()) == 6
    if gloo:
        print(f"[GLOO] connecting rank {rank}", flush=True)
        dist.init_process_group("gloo", init_method=rendezvous, rank=rank,
                                world_size=2, timeout=timedelta(seconds=60))
        net = torch.nn.parallel.DistributedDataParallel(m, find_unused_parameters=True)
    else:
        with torch.no_grad():
            pred = m.eval()(torch.rand(1, 3, 640, 640))[0]
            assert tuple(pred.shape) == (1, 300, 5) and torch.isfinite(pred).all()
        net = m.train()
    try:
        torch.manual_seed(100 + rank)
        for _ in range(2):
            net.zero_grad()
            loss, _ = net(dict(img=torch.rand(2, 3, 128, 128), batch_idx=torch.arange(2),
                               cls=torch.zeros(2, 1), bboxes=torch.tensor([[.4, .4, .1, .1], [.7, .6, .1, .2]])))
            if gloo:
                loss *= dist.get_world_size()
            loss.backward()
            assert torch.isfinite(loss) and m.criterion.nwd_loss and m.criterion.iou_ratio == 0.5
            grad = next(m.parameters()).grad
            assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0
            if gloo:
                other = grad.clone()
                dist.broadcast(other, 0)
                torch.testing.assert_close(grad, other)
        print(f"[OK] rank={rank} gloo={gloo}, loss={loss.item():.4f}, upstream={REV}", flush=True)
    finally:
        if gloo:
            dist.destroy_process_group()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gloo", action="store_true")
    args = p.parse_args()
    print(prepare(), flush=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    with tempfile.TemporaryDirectory() as tmp:
        if args.gloo:
            from torch.multiprocessing import spawn
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            os.environ["USE_LIBUV"] = "0"
            spawn(check, args=(tmp, f"tcp://127.0.0.1:{port}?use_libuv=0"), nprocs=2)
        else:
            previous = Path.cwd()
            try:
                check(0, tmp)
            finally:
                os.chdir(previous)
