"""Create inference-only checkpoint from a TRUSTED local checkpoint. Never overwrites."""
import argparse,sys
from pathlib import Path
P=Path(__file__).resolve().parents[1];p=argparse.ArgumentParser();p.add_argument('--repo',default=str(P.parent));p.add_argument('--weights',required=True);p.add_argument('--out',required=True);a=p.parse_args();sys.path.insert(0,str(Path(a.repo).resolve()))
import torch
from ultralytics.nn.modules.cdg_core import strip_aux
src=Path(a.weights);dst=Path(a.out)
if dst.exists():raise FileExistsError(dst)
ckpt=torch.load(src,map_location='cpu',weights_only=False); model=ckpt.get('ema') or ckpt.get('model')
if model is None:raise ValueError('No model in checkpoint')
model=model.float().eval(); before=sum(p.numel() for p in model.parameters());strip_aux(model);after=sum(p.numel() for p in model.parameters());dst.parent.mkdir(parents=True,exist_ok=True);torch.save({'model':model,'ema':None,'optimizer':None,'epoch':-1,'train_args':ckpt.get('train_args',{})},dst);print('inference only',before,after,dst)
