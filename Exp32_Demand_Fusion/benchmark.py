"""Paired CUDA-event inference benchmark, explicit checkpoints, no data pipeline."""
import argparse,copy,json,statistics
from pathlib import Path
import torch
from .prepare_configs import sha
from .ops import ExchangeStage
from .verify import first_tensor

def time_one(m,x,warm,iters):
    for _ in range(warm):m(x)
    torch.cuda.synchronize();samples=[]
    for _ in range(iters):
        a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
        a.record();m(x);b.record();b.synchronize();samples.append(a.elapsed_time(b)/x.shape[0])
    return samples

def main():
    p=argparse.ArgumentParser();p.add_argument('--weights',type=Path,nargs='+',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--device',default='cuda:0');p.add_argument('--warmup',type=int,default=30);p.add_argument('--iters',type=int,default=100);p.add_argument('--repeat',type=int,default=3);p.add_argument('--flops',action='store_true');a=p.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    assert a.device.startswith('cuda') and torch.cuda.is_available()
    torch.cuda.set_device(torch.device(a.device))
    from ultralytics.nn.tasks import attempt_load_one_weight
    models=[];rows=[]
    for w in a.weights:
        m,_=attempt_load_one_weight(str(w),device=torch.device(a.device),fuse=False);m.eval()
        row={'weights':str(w),'sha256':sha(w),'variant':getattr(m.model[0],'variant','R0'),'checkpoint_params':sum(p.numel() for p in m.parameters())}
        # .pt may already be stripped or fused; call deploy idempotently.
        m.fuse().eval();row['deploy_params']=sum(p.numel() for p in m.parameters());row['routes']={n:v.route_report() for n,v in m.named_modules() if isinstance(v,ExchangeStage) and v.kind=='route'}
        if a.flops:
            try:
                from torch.utils.flop_counter import FlopCounterMode
                with torch.inference_mode(),FlopCounterMode(display=False) as fc:m(torch.zeros(1,3,640,640,device=a.device))
                row['gflops_supported_ops']=fc.get_total_flops()/1e9;row['flops_method']='torch FlopCounterMode (unsupported ops not counted)'
            except Exception as e:row['flops_error']=repr(e)
        models.append(m.cpu());rows.append(row)
    for dtype,batch in [(torch.float32,1),(torch.float16,1),(torch.float16,16)]:
        label=f'{str(dtype).split(".")[-1]}_b{batch}';all_samples=[[] for _ in models]
        x=torch.randn(batch,3,640,640,device=a.device,dtype=dtype)
        with torch.inference_mode():
            for r in range(a.repeat):
                order=list(range(len(models)));order=order if r%2==0 else order[::-1]
                for i in order:
                    m=models[i].to(a.device,dtype=dtype).eval();all_samples[i]+=time_one(m,x,a.warmup,a.iters);m.cpu();torch.cuda.empty_cache()
        for row,s in zip(rows,all_samples):
            med=statistics.median(s);p95=sorted(s)[min(len(s)-1,int(.95*len(s)))];row[label]={'median_ms_per_image':med,'p95_ms_per_image':p95,'fps_from_median':1000/med,'samples':len(s)}
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps({'gpu':torch.cuda.get_device_name(torch.device(a.device)),'torch':torch.__version__,'cuda':torch.version.cuda,'imgsz':640,'repeat':a.repeat,'warmup':a.warmup,'iters':a.iters,'rows':rows},indent=2)+'\n')
    print(a.out)
if __name__=='__main__':main()
