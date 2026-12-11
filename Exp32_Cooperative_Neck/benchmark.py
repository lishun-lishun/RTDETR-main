"""Same CUDA event convention for original N0 and new models, one precision at a time.
No automatic file discovery. Counts supported FLOPs only; not a complete dynamic-op profiler.
"""
import argparse,json,statistics,copy
from pathlib import Path
import torch
from .prepare_configs import sha
from Exp32_Demand_Fusion.ops import ExchangeStage


def timed(m,x,warm,iters):
    with torch.inference_mode():
        for _ in range(warm):m(x)
        torch.cuda.synchronize(x.device);samples=[]
        for _ in range(iters):
            a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True);a.record();m(x);b.record();b.synchronize();samples.append(a.elapsed_time(b)/x.shape[0])
    return samples


def main():
    p=argparse.ArgumentParser();p.add_argument('--weights',nargs='+',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--device',default='cuda:0');p.add_argument('--warmup',type=int,default=30);p.add_argument('--iters',type=int,default=100);p.add_argument('--repeat',type=int,default=3);p.add_argument('--flops',action='store_true');a=p.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    assert a.iters>0 and a.repeat>0 and a.device.startswith('cuda');dev=torch.device(a.device);torch.cuda.set_device(dev)
    from ultralytics.nn.tasks import attempt_load_one_weight
    models=[];rows=[]
    for pth in a.weights:
        m,_=attempt_load_one_weight(str(pth),device=dev,fuse=False);m.eval();root=m.model[0]
        row={'weights':str(pth),'sha256':sha(pth),'variant':getattr(root,'variant','R0'),'exp':getattr(root,'exp','LF0' if root.__class__.__name__=='FrozenL2Backbone' else 'N0'),'checkpoint_params':sum(p.numel() for p in m.parameters())}
        m.fuse().eval();row['deploy_params']=sum(p.numel() for p in m.parameters());row['routes']={n:s.route_report() for n,s in m.named_modules() if hasattr(s,'route_report') and s.route_report() is not None}
        if a.flops:
            from torch.utils.flop_counter import FlopCounterMode
            with torch.inference_mode(),FlopCounterMode(display=False) as fc:m(torch.zeros(1,3,640,640,device=dev))
            row['supported_gflops']=fc.get_total_flops()/1e9
        models.append(m.cpu().float());rows.append(row)
    for dtype,batch in [(torch.float32,1),(torch.float16,1),(torch.float16,16)]:
        label=f'{str(dtype).split(".")[-1]}_b{batch}';samples=[[] for _ in models];x=torch.randn(batch,3,640,640,device=dev,dtype=dtype)
        for r in range(a.repeat):
            order=list(range(len(models)));order=order if r%2==0 else order[::-1]
            for i in order:
                # Do not permanently round reference weights to fp16 across repeats.
                m=copy.deepcopy(models[i]).to(dev,dtype=dtype).eval();samples[i]+=timed(m,x,a.warmup,a.iters);del m;torch.cuda.empty_cache()
        for row,s in zip(rows,samples):
            med=statistics.median(s);row[label]={'median_ms_per_image':med,'p95_ms_per_image':sorted(s)[min(len(s)-1,int(.95*len(s)))],'fps_from_median':1000/med,'samples':len(s)}
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps({'device':a.device,'gpu':torch.cuda.get_device_name(dev),'torch':torch.__version__,'cuda':torch.version.cuda,'imgsz':640,'flops_method':'torch FlopCounterMode supported operators only','rows':rows},indent=2)+'\n');print(a.out)
if __name__=='__main__':main()
