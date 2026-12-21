"""CPU checks of the PSC prototype: same function as the tested official-repo version, fusion, gradients, multiply-adds, control, native parts untouched."""
import sys; sys.path[:0] = [".", "reports/paper_mechanisms_20261221"]
import torch, psc_front as F2
from ultralytics.nn.tasks import RTDETRDetectionModel
torch.set_num_threads(6); torch.manual_seed(0); x = torch.rand(2, 3, 160, 160)
sys.path.insert(0, "E:/code/RT-DETR/RT-DETR/rtdetr_pytorch")
import importlib.util, types
R0 = "E:/code/RT-DETR/RT-DETR/rtdetr_pytorch/src"  # load only the backbone files: the package __init__ needs the dataset libraries, which this environment lacks
for name, path in (("src", R0), ("src.nn", R0 + "/nn"), ("src.nn.backbone", R0 + "/nn/backbone")): m = types.ModuleType(name); m.__path__ = [path]; sys.modules[name] = m
from src.nn.backbone.psc import PSCResNet
for P in (2, 4):
    for same in (False, True):
        o, m = PSCResNet(phases=P, same_phase=same).eval(), F2.PSCFront(P, same).eval()
        ov = [v for k, v in o.state_dict().items() if k.startswith("psc_")]
        order = lambda l: [l.conv_a, l.conv_b, l.norm_a, l.norm_b]
        ol = [*o.psc_stem] + [l for b in o.psc_blocks for l in (b.branch2a, b.branch2b, b.short) if l is not None]; ml = [*m.stem] + [l for b in m.blocks for l in (b.c1, b.c2, b.sh) if l is not None]
        assert len(ol) == len(ml)
        for a, b in zip(ol, ml):
            for p, q in zip(order(a), (b.a, b.b, b.na, b.nb)): q.load_state_dict(p.state_dict())
        with torch.no_grad():
            y = m(x); e1 = (y - o(x)[0]).abs().max().item(); m.fuse(); e2 = (y - m(x)).abs().max().item()
        assert e1 < 1e-5 and e2 < 1e-4, (P, same, e1, e2); print(f"P={P} same={same}: equals official {e1:.1e}, fused {e2:.1e}")
def macs(m, x):
    t = [0]; h = [l.register_forward_hook(lambda l, a, o: t.__setitem__(0, t[0] + o.numel() * l.in_channels * l.kernel_size[0] ** 2)) for l in m.modules() if isinstance(l, torch.nn.Conv2d)]
    act = [0]; h += [l.register_forward_hook(lambda l, a, o: act.__setitem__(0, act[0] + o.numel())) for l in m.modules() if isinstance(l, torch.nn.Conv2d)]
    with torch.no_grad(): m(x)
    [k.remove() for k in h]; return t[0], act[0]
torch.manual_seed(0); n = RTDETRDetectionModel("ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml", nc=1, verbose=False); before = {k: v.clone() for k, v in n.state_dict().items()}
front = torch.nn.Sequential(*[n.model[i] for i in range(6)]).eval(); z = torch.rand(1, 3, 640, 640); base = macs(front, z)
for P, r in ((2, None), (4, None), (2, 4)): F2.R = r; q = macs(F2.PSCFront(P).eval(), z); print(f"front P={P} b=C/{r or P}: multiply-adds x{q[0] / base[0]:.3f}, activations x{q[1] / base[1]:.3f}")
F2.attach(n, 2); after = n.state_dict(); assert all(torch.equal(after[k], v) for k, v in before.items() if int(k.split(".")[1]) > 5); print("layers 6-28 keep their weights")
n.train(); f = n.model[0]; f(torch.rand(2, 3, 160, 160)).square().sum().backward(); assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in f.parameters()); print("every PSC parameter gets a gradient")
