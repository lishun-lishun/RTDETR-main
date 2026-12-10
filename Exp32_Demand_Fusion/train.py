"""Run with python -m Exp32_Demand_Fusion.train. One GPU; dry run unless --execute."""
import argparse, hashlib, json, os, subprocess
from pathlib import Path
from .specs import SPECS, NECKS
from .prepare_configs import load_config, ROOT, HERE, sha, write_once
RECIPE=dict(epochs=150,patience=0,batch=8,imgsz=640,optimizer='AdamW',lr0=.0001,lrf=.1,momentum=.9,weight_decay=.0001,warmup_epochs=5.,cos_lr=True,amp=True,mosaic=0.,close_mosaic=0,mixup=0.,copy_paste=0.,deterministic=False,workers=8,pretrained=False,plots=True)

def cmd(*args): return subprocess.check_output(args,cwd=ROOT,text=True).strip()

def main():
    p=argparse.ArgumentParser();p.add_argument('--exp',choices=SPECS,required=True);p.add_argument('--neck',choices=NECKS,default='paper_native');p.add_argument('--data',default='dataset/DUT-Anti-UAV.yaml');p.add_argument('--dataset',default='DUT-Anti-UAV');p.add_argument('--device',default='0');p.add_argument('--seed',type=int,default=0);p.add_argument('--epochs',type=int,default=150);p.add_argument('--workers',type=int,default=8);p.add_argument('--execute',action='store_true');a=p.parse_args()
    if not a.device.isdigit(): p.error('One physical CUDA GPU ID only')
    if os.environ.get('CUDA_VISIBLE_DEVICES') not in (None,'',a.device): p.error('Do not mix conflicting CUDA_VISIBLE_DEVICES with --device. Use physical index, unset mask.')
    for field in (a.dataset,):
        if not field or Path(field).name!=field or field in ('.','..'): p.error('dataset must be simple name')
    cfg=load_config(a.neck,a.exp)
    data=Path(a.data).expanduser();data=data if data.is_absolute() else ROOT/data
    if not data.is_file(): raise FileNotFoundError(data)
    project=ROOT/'Final_Exp32_Demand_Fusion'/a.neck/a.dataset
    name=f'{a.exp}_seed{a.seed}_e{a.epochs}';run=project/name
    kw={**RECIPE,'task':'detect','mode':'train','epochs':a.epochs,'workers':a.workers,'seed':a.seed,'device':a.device,'model':str(cfg),'data':str(data),'project':str(project),'name':name,'exist_ok':True}
    print(json.dumps(kw,indent=2));print('EXECUTE' if a.execute else 'DRY RUN')
    if not a.execute:return
    if run.exists(): raise FileExistsError(f'Existing run {run}; do not overwrite')
    # Import existing project's explicit dataset path resolver and pretrained pinning.
    # Actual paths and SHA are recorded, including any resolver fallback.
    from RTDETR_Exp31_32_Ablation.train_8exp import resolve_abs_dataset_yaml
    from ultralytics.nn.modules.hrnet_lite_suite import _locate_or_download_hrnet_w18
    from ultralytics.nn import tasks
    from ultralytics.models.utils.loss import DETRLoss
    from .trainer import DemandTrainer
    from .ops import ExchangeStage
    if not hasattr(tasks,'HRNetDemandExp32'): raise RuntimeError('Run install.py --apply first')
    if getattr(DETRLoss,'_inner_nwd_patched',False): raise RuntimeError('Unexpected InnerNWD patch active')
    ckpt=_locate_or_download_hrnet_w18().resolve();os.environ['RTHRNET_PRETRAINED']=str(ckpt)
    run.mkdir(parents=True,exist_ok=False)
    kw['data']=str(resolve_abs_dataset_yaml(a.dataset,str(data),out_root=run).resolve())
    import yaml
    resolved=yaml.safe_load(Path(kw['data']).read_text())
    if resolved['val']==resolved['test']:raise RuntimeError('Resolved val/test identical; create independent split before this suite')
    (run/'model_config.yaml').write_bytes(cfg.read_bytes())
    meta={'exp':a.exp,'neck':a.neck,'config_sha256':sha(cfg),'data_sha256':sha(kw['data']),'source_data_sha256':sha(data),'pretrained':str(ckpt),'pretrained_sha256':sha(ckpt),'git_commit':cmd('git','rev-parse','HEAD'),'git_status':cmd('git','status','--short'),'code_sha256':{str(f.relative_to(ROOT)):sha(f) for f in [*HERE.glob('*.py'),ROOT/'ultralytics/nn/tasks.py',ROOT/'ultralytics/nn/modules/hrnet_lite_suite.py',ROOT/'ultralytics/nn/modules/exp28_plus.py',ROOT/'ultralytics/nn/modules/exp32_demand.py']},'recipe':kw}
    write_once(run/'launch.json',json.dumps(meta,indent=2)+'\n')
    def log_routes(tr):
        models={'train':tr.model,'ema':getattr(getattr(tr,'ema',None),'ema',None)}
        record={'epoch':tr.epoch+1}
        for label,m in models.items():
            if m is None:continue
            record[label]={k:v.route_report() for k,v in m.named_modules() if isinstance(v,ExchangeStage) and v.kind=='route'}
        with (run/'routes.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
    trainer=DemandTrainer(overrides=kw)
    trainer.add_callback('on_fit_epoch_end',log_routes)
    trainer.train()

if __name__=='__main__':main()
