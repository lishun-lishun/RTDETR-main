"""Inspect learned routes, query weights and CFUR approximation error.
Use explicit validation images. Direct resize is a diagnostic preprocessing,
not the official AP evaluator. No training and no persistent hooks/state.
"""
import argparse,json
from pathlib import Path
import torch
from .ops import ExchangeStage
from .prepare_configs import sha

def main():
    p=argparse.ArgumentParser();p.add_argument('--weights',required=True,type=Path);p.add_argument('--image',nargs='+',required=True,type=Path);p.add_argument('--device',default='cuda:0');p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    from PIL import Image
    import numpy as np
    from ultralytics.nn.tasks import attempt_load_one_weight
    m,_=attempt_load_one_weight(str(a.weights),device=torch.device(a.device),fuse=False);m.eval();records=[]
    stages={n:s for n,s in m.named_modules() if isinstance(s,ExchangeStage)}
    for path in a.image:
        x=torch.from_numpy(np.array(Image.open(path).convert('RGB').resize((640,640)),copy=True)).permute(2,0,1)[None].to(a.device).float()/255
        report={'image':str(path),'stages':{}};hooks=[]
        def hook(name):
            def fn(stage,args):
                diag=[];stage.forward(args[0],diagnostics=diag)
                report['stages'][name]={'trace':diag,'route':stage.route_report()}
            return fn
        try:
            for n,s in stages.items():hooks.append(s.register_forward_pre_hook(hook(n)))
            with torch.inference_mode():m(x)
        finally:
            for h in hooks:h.remove()
        records.append(report)
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps({'weights_sha256':sha(a.weights),'preprocess':'RGB direct resize 640x640; diagnostic only','records':records},indent=2)+'\n')
if __name__=='__main__':main()
