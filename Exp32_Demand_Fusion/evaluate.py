"""Explicit checkpoint only, no discovery/cache. Test requires explicit opt-in."""
import argparse,json,csv
from pathlib import Path
from .prepare_configs import sha, ROOT

def main():
    p=argparse.ArgumentParser();p.add_argument('--weights',type=Path,required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--split',choices=['val','test'],default='val');p.add_argument('--frozen-test',action='store_true');p.add_argument('--device',default='0');p.add_argument('--out',type=Path,required=True);p.add_argument('--monitor-incomplete',action='store_true');a=p.parse_args()
    if a.split=='test' and not a.frozen_test:p.error('Only evaluate test after architecture selection is frozen: --frozen-test')
    if not a.weights.is_file() or not a.data.is_file():raise FileNotFoundError('weights or data')
    if a.out.exists():raise FileExistsError(a.out)
    # Suite weights must reside in the original run and carry provenance.
    run=a.weights.resolve().parent.parent
    meta_path=run/'launch.json';results_path=run/'results.csv'
    if not meta_path.is_file() or not results_path.is_file():raise RuntimeError('Missing run provenance/results.csv')
    meta=json.loads(meta_path.read_text());expected=int(meta['recipe']['epochs']);rows=list(csv.DictReader(results_path.open()))
    completed=len(rows)>=expected
    if not completed and not a.monitor_incomplete:raise RuntimeError(f'Incomplete run: {len(rows)}/{expected} rows')
    if a.split=='test' and not completed:raise RuntimeError('Incomplete model cannot be used for formal test')
    if sha(a.data)!=meta['data_sha256']:raise RuntimeError('Use exact resolved data YAML recorded in launch.json')
    import yaml
    for rel,digest in meta['code_sha256'].items():
        f=ROOT/rel
        if not f.is_file() or sha(f)!=digest:raise RuntimeError(f'Code differs from training: {rel}')
    from ultralytics import RTDETR
    import torch
    m=RTDETR(str(a.weights));bb=m.model.model[0];actual=getattr(bb,'variant','R0')
    if actual!=meta['exp']:raise RuntimeError(f'Checkpoint identity mismatch: {actual} != {meta["exp"]}')
    config=run/'model_config.yaml'
    if sha(config)!=meta['config_sha256']:raise RuntimeError('Saved config hash mismatch')
    spec=yaml.safe_load(config.read_text())
    if m.model.yaml['head']!=spec['head'] or m.model.yaml['backbone']!=spec['backbone']:raise RuntimeError('Checkpoint architecture differs from manifest')
    # Use explicit eval + fuse; RTDETR evaluator may also fuse idempotently.
    m.model.eval();m.model.fuse().eval()
    a.out.parent.mkdir(parents=True,exist_ok=True)
    v=m.val(data=str(a.data),split=a.split,imgsz=640,batch=8,device=a.device,plots=False,project=str(a.out.parent/'val_artifacts'),name=a.out.stem,exist_ok=False)
    import numpy as np
    pp,rr=float(v.box.mp),float(v.box.mr)
    ap=np.asarray(v.box.all_ap)
    detail={'P':pp,'R':rr,'F1':2*pp*rr/max(pp+rr,1e-12),'mAP50':float(v.box.map50),'mAP75':float(v.box.map75),'mAP50:95':float(v.box.map),'AP_by_IoU':ap.mean(axis=0).tolist() if ap.ndim==2 and len(ap) else []}
    r={'detection':detail,'weights_sha256':sha(a.weights),'data_sha256':sha(a.data),'split':a.split,'epochs_logged':len(rows),'epochs_expected':expected,'complete':completed,'exp':actual,'neck':meta['neck'],'metrics':{k:float(x) for k,x in v.results_dict.items()}}
    a.out.write_text(json.dumps(r,indent=2)+'\n');print(r)
if __name__=='__main__':main()
