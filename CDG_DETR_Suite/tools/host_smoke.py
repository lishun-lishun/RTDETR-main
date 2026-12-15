"""Requires installed host. Full network synthetic forward/backward, optional CUDA benchmark.
No training data downloads, no checkpoint downloads. Report uncounted operations separately.
"""
import argparse,sys,copy,time,json
from pathlib import Path
P=Path(__file__).resolve().parents[1];p=argparse.ArgumentParser();p.add_argument('--repo',default=str(P.parent));p.add_argument('--device',default='cpu');p.add_argument('--size',type=int,default=128);p.add_argument('--only',default='E0,E1,E2,E3,E4,E5,E6,E7');p.add_argument('--benchmark',action='store_true');p.add_argument('--backward',action='store_true');a=p.parse_args();sys.path.insert(0,str(Path(a.repo).resolve()))
import torch
from ultralytics.nn.tasks import RTDETRDetectionModel
from ultralytics.nn.modules.cdg_core import strip_aux,set_epoch

def flat(x):
    if torch.is_tensor(x):return [x]
    if isinstance(x,(list,tuple)):return [t for e in x for t in flat(e)]
    if isinstance(x,dict):return [t for e in x.values() for t in flat(e)]
    return []
def compare(y,z):
    yy,zz=flat(y),flat(z);assert yy and len(yy)==len(zz)
    for u,v in zip(yy,zz):
        assert torch.isfinite(u).all() and torch.isfinite(v).all();torch.testing.assert_close(u,v,atol=1e-5,rtol=1e-5)
for prefix in a.only.split(','):
    path,=list((P/'configs/generated').glob(prefix+'_*.yaml'));m=RTDETRDetectionModel(cfg=str(path),nc=1,verbose=False).to(a.device).eval(); x=torch.randn(2,3,a.size,a.size,device=a.device)
    with torch.no_grad():
        y=m(x); deploy=strip_aux(copy.deepcopy(m)).eval();z=deploy(x);compare(y,z)
    train_params=sum(p.numel() for p in m.parameters());deploy_params=sum(p.numel() for p in deploy.parameters());print(path.stem,'train',train_params,'deploy',deploy_params,'strip equivalent',flush=True)
    if a.backward:
        m.train();set_epoch(m,20)
        for empty in (False,True):
            m.zero_grad(set_to_none=True); boxes=torch.empty(0,4,device=a.device) if empty else torch.tensor([[.5,.5,.04,.04],[.7,.7,.03,.03]],device=a.device);ids=torch.empty(0,device=a.device) if empty else torch.tensor([0,1],device=a.device)
            batch={'img':x,'bboxes':boxes,'batch_idx':ids,'cls':torch.zeros(len(ids),1,device=a.device)}
            loss,items=m.loss(batch);assert torch.isfinite(loss).all() and len(items)==3;loss.backward();assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
            missing=[n for n,p in m.named_parameters() if p.requires_grad and p.grad is None];print('empty',empty,'loss',float(loss.detach()),'missing_grad',missing[:20],flush=True)
    if a.benchmark:
        if not a.device.startswith('cuda'):raise ValueError('CUDA only')
        # The dynamic operator is included; no claims of BN-fused equivalence.
        for dtype,b in ((torch.float32,1),(torch.float16,1),(torch.float16,16)):
            model=copy.deepcopy(deploy).to(dtype=dtype);inp=torch.randn(b,3,a.size,a.size,device=a.device,dtype=dtype)
            with torch.inference_mode():
                for _ in range(30):model(inp)
                torch.cuda.synchronize();times=[];torch.cuda.reset_peak_memory_stats()
                for _ in range(3):
                    t=time.perf_counter()
                    for _ in range(100):model(inp)
                    torch.cuda.synchronize();times.append((time.perf_counter()-t)*10)
            ms=sorted(times)[1];print(json.dumps({'model':path.stem,'dtype':str(dtype),'batch':b,'batch_ms':ms,'fps':b*1000/ms,'peak_allocated_MiB':torch.cuda.max_memory_allocated()/2**20}))
            del model,inp
    del m,deploy
