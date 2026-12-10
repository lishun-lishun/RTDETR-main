"""Export an explicit trusted checkpoint to physically pruned/fused inference .pt."""
import argparse,copy,json
from pathlib import Path
import torch
from .ops import ExchangeStage
from .verify import first_tensor, assert_prediction_set
from .prepare_configs import sha

def main():
    p=argparse.ArgumentParser();p.add_argument('--weights',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--device',default='cuda:0');p.add_argument('--imgsz',type=int,default=640);a=p.parse_args()
    if a.out.exists() or a.out.with_suffix('.json').exists():raise FileExistsError(a.out)
    from ultralytics.nn.tasks import attempt_load_one_weight
    m,_=attempt_load_one_weight(str(a.weights),device=torch.device(a.device),fuse=False);m.eval()
    x=torch.randn(1,3,a.imgsz,a.imgsz,device=a.device);before=sum(p.numel() for p in m.parameters())
    with torch.inference_mode():
        y=first_tensor(m(x));m2=copy.deepcopy(m).eval()
        routes={n:u.route_report() for n,u in m2.named_modules() if isinstance(u,ExchangeStage) and u.kind=='route'}
        for u in m2.modules():
            if isinstance(u,ExchangeStage):u.prune_routes()
        torch.testing.assert_close(y,first_tensor(m2(x)),atol=1e-6,rtol=1e-5)
        m2.fuse().eval();yp=first_tensor(m2(x));prediction_error=assert_prediction_set(y,yp)
    a.out.parent.mkdir(parents=True,exist_ok=True);torch.save({'model':m2.cpu(),'ema':None,'optimizer':None,'epoch':-1,'train_args':getattr(m,'args',{}),'inference_only':True},a.out)
    a.out.with_suffix('.json').write_text(json.dumps({'source_sha256':sha(a.weights),'output_sha256':sha(a.out),'source_params':before,'deploy_params':sum(p.numel() for p in m2.parameters()),'routes':routes,'max_abs_error':prediction_error},indent=2)+'\n')
    print('Saved inference-only checkpoint:',a.out)
if __name__=='__main__':main()
