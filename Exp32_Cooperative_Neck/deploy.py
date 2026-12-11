"""Export an inference-only physically pruned and fused checkpoint, not a resume file."""
import argparse,json
from pathlib import Path
import torch
from .prepare_configs import sha
from Exp32_Demand_Fusion.verify import first_tensor,assert_prediction_set


def main():
    p=argparse.ArgumentParser();p.add_argument('--weights',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--device',default='cuda:0');p.add_argument('--imgsz',type=int,default=640);a=p.parse_args()
    if a.out.exists() or a.out.with_suffix('.json').exists():raise FileExistsError(a.out)
    from ultralytics.nn.tasks import attempt_load_one_weight
    m,_=attempt_load_one_weight(str(a.weights),device=torch.device(a.device),fuse=False);m.eval();torch.manual_seed(0)
    x=torch.randn(1,3,a.imgsz,a.imgsz,device=a.device);n=sum(p.numel() for p in m.parameters())
    with torch.no_grad():
        y=first_tensor(m(x));m.fuse().eval();err=assert_prediction_set(y,first_tensor(m(x)))
        m.fuse().eval();assert_prediction_set(y,first_tensor(m(x)))
    routes={k:v.route_report() for k,v in m.named_modules() if hasattr(v,'route_report') and v.route_report() is not None}
    row={'source_sha256':sha(a.weights),'checkpoint_params':n,'deploy_params':sum(p.numel() for p in m.parameters()),'routes':routes,'prediction_set_max_error':err,'inference_only':True}
    a.out.parent.mkdir(parents=True,exist_ok=True);torch.save({'model':m.cpu(),'epoch':-1,'optimizer':None,'ema':None,'train_args':getattr(m,'args',{})},a.out)
    row['deploy_sha256']=sha(a.out);a.out.with_suffix('.json').write_text(json.dumps(row,indent=2)+'\n');print(row)
if __name__=='__main__':main()
