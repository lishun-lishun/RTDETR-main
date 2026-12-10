"""Actual-fork integration check (run on server); never starts training."""
import argparse,copy,gc,tempfile
from pathlib import Path
import torch,yaml
from .specs import SPECS,NECKS
from .prepare_configs import load_config
from .ops import ExchangeStage


def assert_outputs(a,b,rtol=5e-4,atol=2e-4):
    if isinstance(a,torch.Tensor):torch.testing.assert_close(a,b,rtol=rtol,atol=atol)
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b):assert_outputs(x,y,rtol,atol)
    elif a is None:assert b is None
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:assert_outputs(a[k],b[k],rtol,atol)


def first_tensor(x):
    if isinstance(x,torch.Tensor):return x
    if isinstance(x,(list,tuple)):return first_tensor(x[0])
    raise TypeError(type(x))


def assert_prediction_set(expected, actual):
    """RT-DETR top-k can reorder queries with nearly equal encoder scores."""
    from scipy.optimize import linear_sum_assignment
    assert expected.shape == actual.shape
    max_error = 0.
    for reference, candidate in zip(expected, actual):
        distances = torch.cdist(reference.float(), candidate.float(), p=float('inf'))
        rows, cols = linear_sum_assignment(distances.cpu().numpy())
        assert_outputs(reference[rows], candidate[cols])
        max_error = max(max_error, (reference[rows] - candidate[cols]).abs().max().item())
    return max_error


def main():
    p=argparse.ArgumentParser();p.add_argument('--exp',default='all',choices=[*SPECS,'all']);p.add_argument('--neck',choices=NECKS,default='paper_native');p.add_argument('--device',default='cuda:0');p.add_argument('--imgsz',type=int,default=160);p.add_argument('--backward',action='store_true');a=p.parse_args()
    torch.backends.cudnn.allow_tf32 = False
    assert a.imgsz>=128 and a.imgsz%32==0
    from .trainer import build_paired
    from ultralytics.utils.torch_utils import ModelEMA
    for key in SPECS if a.exp=='all' else [a.exp]:
        torch.manual_seed(0)
        d=yaml.safe_load(load_config(a.neck,key).read_text());d['backbone'][0][3][0]=False # offline smoke only
        m=build_paired(d,nc=1,verbose=False).to(a.device)
        x=torch.randn(2,3,a.imgsz,a.imgsz,device=a.device)
        m.eval()
        with torch.no_grad():
            outputs=m.model[0](x)
            assert [tuple(t.shape) for t in outputs]==[(2,c,a.imgsz//s,a.imgsz//s) for c,s in zip((36,72,144),(8,16,32))]
            y=m(x);assert torch.isfinite(first_tensor(y)).all()
        if a.backward:
            m.train();ema=ModelEMA(m);optim=torch.optim.AdamW(m.parameters(),lr=1e-4)
            new={n:p for n,p in m.named_parameters() if '.bank.' in n or n.endswith('.logits')}
            old={n:p.detach().clone() for n,p in new.items()}
            received_gradient=set()
            amp=a.device.startswith('cuda')
            # Two synthetic steps leave no time for the scaler's normal backoff.
            scaler=torch.cuda.amp.GradScaler(enabled=amp, init_scale=32.0)
            for empty in (False, False, True):
                optim.zero_grad(set_to_none=True)
                b={'img':x,'batch_idx':torch.empty(0,device=a.device) if empty else torch.tensor([0.,1.],device=a.device),'cls':torch.empty((0,1),device=a.device) if empty else torch.zeros(2,1,device=a.device),'bboxes':torch.empty((0,4),device=a.device) if empty else torch.tensor([[.5,.5,.05,.05],[.3,.4,.03,.03]],device=a.device)}
                with torch.autocast(device_type='cuda' if amp else 'cpu',dtype=torch.float16 if amp else torch.bfloat16,enabled=amp): loss,items=m.loss(b)
                assert torch.isfinite(loss)
                scaler.scale(loss).backward();scaler.unscale_(optim)
                assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
                if not empty and new:
                    for n,param in new.items():
                        assert param.grad is not None, f'{key}: no gradient {n}'
                        if param.grad.count_nonzero():
                            received_gradient.add(n)
                scaler.step(optim);scaler.update();ema.update(m)
            assert received_gradient == set(new), f'{key}: zero gradients {set(new)-received_gradient}'
            for n,param in new.items(): assert not torch.equal(old[n],param),f'unchanged {n}'
            del ema,optim,old,new
        m.eval()
        with torch.no_grad():
            expected=m(x)
            pruned=copy.deepcopy(m).eval()
            for u in pruned.modules():
                if isinstance(u,ExchangeStage):u.prune_routes()
            assert_outputs(first_tensor(expected),first_tensor(pruned(x)),rtol=1e-5,atol=1e-6)
            fused=pruned.fuse().eval()
            # Compare actual detector predictions, not just backbone shapes.
            assert_prediction_set(first_tensor(expected),first_tensor(fused(x)))
            fused.fuse().eval();assert_prediction_set(first_tensor(expected),first_tensor(fused(x)))
            with tempfile.TemporaryDirectory() as td:
                path=Path(td)/'model.pt';torch.save({'model':fused.cpu()},path)
                # Trusted locally produced checkpoint only.
                try:r=torch.load(path,map_location=a.device,weights_only=False)['model'].eval()
                except TypeError:r=torch.load(path,map_location=a.device)['model'].eval()
                assert_prediction_set(first_tensor(expected),first_tensor(r(x)))
        print(f'PASS {key} params={sum(p.numel() for p in m.parameters())} deploy_params={sum(p.numel() for p in fused.parameters())} shape, finite, prune and fuse prediction equality, checkpoint roundtrip; backward={a.backward}',flush=True)
        del m,pruned,fused,r,x,expected,y,outputs;gc.collect()
        if torch.cuda.is_available():torch.cuda.empty_cache()
if __name__=='__main__':main()
