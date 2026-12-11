"""Explicit, provenance-checked completed run. Val by default, test only after freeze."""
import argparse,csv,json
from pathlib import Path
import yaml
from .prepare_configs import ROOT,sha


def main():
    p=argparse.ArgumentParser();p.add_argument('--weights',type=Path,required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--device',default='0');p.add_argument('--split',choices=['val','test'],default='val');p.add_argument('--frozen-test',action='store_true');a=p.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    if a.split=='test' and not a.frozen_test:p.error('Test only after selection freeze')
    run=a.weights.resolve().parent.parent;meta=json.loads((run/'launch.json').read_text());done=json.loads((run/'complete.json').read_text());rows=list(csv.DictReader((run/'results.csv').open()))
    if meta['recipe']['epochs']!=150 or len(rows)!=150 or done['epochs']!=150 or sha(a.weights)!=done['best_sha256']:raise RuntimeError('Need completed 150 epoch best.pt')
    if sha(a.data)!=meta['data_sha256']:raise RuntimeError('Use resolved dataset YAML from launch.json')
    for rel,d in meta['code_sha256'].items():
        if sha(ROOT/rel)!=d:raise RuntimeError(f'Source changed since training: {rel}')
    from ultralytics import RTDETR
    m=RTDETR(str(a.weights));root=m.model.model[0];exp=meta['exp'];actual=getattr(root,'exp','LF0' if root.__class__.__name__=='FrozenL2Backbone' else None)
    if exp!=actual:raise RuntimeError(f'Wrong model identity: {exp} vs {actual}')
    cfg=run/'model_config.yaml';spec=yaml.safe_load(cfg.read_text())
    if sha(cfg)!=meta['config_sha256'] or any(m.model.yaml[k]!=spec[k] for k in ('head','backbone')):raise RuntimeError('Architecture mismatch')
    m.model.eval().fuse().eval()
    a.out.parent.mkdir(parents=True,exist_ok=True)
    v=m.val(data=str(a.data),split=a.split,imgsz=640,batch=8,device=a.device,plots=False,project=str(a.out.parent/'val_artifacts'),name=a.out.stem,exist_ok=False)
    import numpy as np
    pp,rr=float(v.box.mp),float(v.box.mr);ap=np.asarray(v.box.all_ap)
    result={'exp':exp,'backbone':meta['backbone'],'split':a.split,'weights_sha256':sha(a.weights),'data_sha256':sha(a.data),'plan':meta.get('plan'),'P':pp,'R':rr,'F1':2*pp*rr/max(pp+rr,1e-12),'mAP50':float(v.box.map50),'mAP75':float(v.box.map75),'mAP50:95':float(v.box.map),'AP_by_IoU':ap.mean(0).tolist() if ap.ndim==2 and len(ap) else []}
    a.out.write_text(json.dumps(result,indent=2)+'\n');print(result)
if __name__=='__main__':main()
