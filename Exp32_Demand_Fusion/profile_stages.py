"""Separate hooked timing pass, NOT the unhooked end-to-end benchmark."""
import argparse,json,statistics
from pathlib import Path
import torch
from .prepare_configs import sha

def main():
    p=argparse.ArgumentParser();p.add_argument('--weights',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--device',default='cuda:0');p.add_argument('--batch',type=int,default=1);p.add_argument('--fp16',action='store_true');p.add_argument('--iters',type=int,default=50);a=p.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    torch.cuda.set_device(torch.device(a.device))
    from ultralytics.nn.tasks import attempt_load_one_weight
    m,_=attempt_load_one_weight(str(a.weights),device=torch.device(a.device),fuse=False);m.eval();m.fuse().eval()
    if a.fp16:m.half()
    bb=m.model[0];x=torch.randn(a.batch,3,640,640,device=a.device,dtype=next(m.parameters()).dtype)
    stages={'backbone':bb,'stage2':bb.stage2,'stage3':bb.stage3,'stage4':bb.stage4,'haar_fold':bb.p2_fold_to_p3}
    starts={};pairs={k:[] for k in stages};hs=[]
    def begin(name):
        def f(*_):
            e=torch.cuda.Event(enable_timing=True);e.record();starts[name]=e
        return f
    def end(name):
        def f(*_):
            e=torch.cuda.Event(enable_timing=True);e.record();pairs[name].append((starts[name],e))
        return f
    with torch.inference_mode():
        for _ in range(30):m(x)
        torch.cuda.synchronize()
        try:
            for name,s in stages.items():hs.extend((s.register_forward_pre_hook(begin(name)),s.register_forward_hook(end(name))))
            for _ in range(a.iters):m(x)
            torch.cuda.synchronize()
        finally:
            for h in hs:h.remove()
    report={k:statistics.median(s.elapsed_time(e)/a.batch for s,e in v) for k,v in pairs.items() if v}
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps({'weights_sha256':sha(a.weights),'batch':a.batch,'fp16':a.fp16,'median_ms_per_image':report,'note':'hooked pass; stages nested in backbone, do not add them to backbone total'},indent=2)+'\n');print(report)
if __name__=='__main__':main()
