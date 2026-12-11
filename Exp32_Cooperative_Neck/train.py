"""Explicit single physical GPU training. Never overwrite or auto-resume."""
import argparse,json,os,subprocess
from pathlib import Path
from .specs import EXPS,PLAN_REQUIRED,NATIVE_RECIPE
from .prepare_configs import ROOT,HERE,build,sha,write_once


def main():
    p=argparse.ArgumentParser();p.add_argument('--exp',choices=EXPS,required=True);p.add_argument('--plan',type=Path);p.add_argument('--budget-fraction',type=float,default=.5);p.add_argument('--dataset',default='DUT-Anti-UAV');p.add_argument('--data',default='dataset/DUT-Anti-UAV.yaml');p.add_argument('--device',default='0');p.add_argument('--epochs',type=int,default=150);p.add_argument('--seed',type=int,default=0);p.add_argument('--workers',type=int,default=8);p.add_argument('--execute',action='store_true');a=p.parse_args()
    if not a.device.isdigit() or os.environ.get('CUDA_VISIBLE_DEVICES') not in (None,'',a.device):p.error('One physical GPU; unset conflicting CUDA_VISIBLE_DEVICES')
    if a.epochs<1 or Path(a.dataset).name!=a.dataset or a.dataset in ('','.','..'):p.error('Invalid epoch/dataset')
    plan=json.loads(a.plan.read_text()) if a.plan else None
    if (a.exp in PLAN_REQUIRED)!=(plan is not None):p.error('Exactly NL1/LF0 require --plan')
    if plan is not None and plan.get('dataset')!=a.dataset:p.error('Route plan must come from this dataset')
    cfg=build(a.exp,plan,a.budget_fraction);data=Path(a.data).expanduser().resolve()
    if not data.is_file():raise FileNotFoundError(data)
    if plan is not None and plan.get('source_data_sha256')!=sha(data):raise RuntimeError('Plan dataset config differs from this run')
    project=ROOT/'Final_Exp32_Cooperative_Neck'/'slim_exp32'/a.dataset;name=f'{cfg.stem}_seed{a.seed}_e{a.epochs}';run=project/name
    kw={**NATIVE_RECIPE,'task':'detect','mode':'train','epochs':a.epochs,'seed':a.seed,'workers':a.workers,'device':a.device,'model':str(cfg),'data':str(data),'project':str(project),'name':name,'exist_ok':True}
    print(json.dumps(kw,indent=2));print('EXECUTE' if a.execute else 'DRY RUN')
    if not a.execute:return
    if run.exists():raise FileExistsError(f'Refusing to overwrite {run}')
    from ultralytics.nn import tasks
    from ultralytics.models.utils.loss import DETRLoss
    from ultralytics.nn.modules.hrnet_lite_suite import _locate_or_download_hrnet_w18
    from RTDETR_Exp31_32_Ablation.train_8exp import resolve_abs_dataset_yaml
    from Exp32_Demand_Fusion.ops import ExchangeStage
    from .trainer import CooperativeTrainer
    from .model import CooperativeBackboneNeck
    if not hasattr(tasks,'CooperativeBackboneNeck'):raise RuntimeError('Run install --apply')
    if getattr(DETRLoss,'_inner_nwd_patched',False):raise RuntimeError('Unexpected InnerNWD patch')
    ckpt=_locate_or_download_hrnet_w18().resolve();os.environ['RTHRNET_PRETRAINED']=str(ckpt)
    run.mkdir(parents=True,exist_ok=False)
    kw['data']=str(resolve_abs_dataset_yaml(a.dataset,str(data),out_root=run).resolve())
    import yaml
    d=yaml.safe_load(Path(kw['data']).read_text())
    if d.get('val')==d.get('test'):raise RuntimeError('Independent val/test required')
    if plan is not None and plan.get('resolved_data_sha256')!=sha(kw['data']):raise RuntimeError('Resolved data configuration differs from L2 plan source')
    (run/'model_config.yaml').write_bytes(cfg.read_bytes())
    files=[*HERE.glob('*.py'),*list((ROOT/'Exp32_Demand_Fusion').glob('*.py')),*[ROOT/x for x in ('ultralytics/nn/tasks.py','ultralytics/nn/modules/hrnet_lite_suite.py','ultralytics/nn/modules/exp28_plus.py','ultralytics/nn/modules/exp32_demand.py')]]
    meta={'exp':a.exp,'backbone':EXPS[a.exp][0],'neck':'slim_exp32_cooperative','plan':plan,'config_sha256':sha(cfg),'data_sha256':sha(kw['data']),'source_data_sha256':sha(data),'pretrained_sha256':sha(ckpt),'pretrained':str(ckpt),'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'git_status':subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True),'code_sha256':{str(f.relative_to(ROOT)):sha(f) for f in files},'recipe':kw}
    write_once(run/'launch.json',json.dumps(meta,indent=2)+'\n')
    def log(tr):
        record={'epoch':tr.epoch+1,'last_batch_aux':{k:float(v.cpu()) for k,v in getattr(tr.model,'aux_latest',{}).items()}}
        for label,m in [('train',tr.model),('ema',getattr(getattr(tr,'ema',None),'ema',None))]:
            if m is None:continue
            record[label]={k:v.route_report() for k,v in m.named_modules() if isinstance(v,(ExchangeStage,CooperativeBackboneNeck)) and v.route_report() is not None}
        with (run/'routes_aux.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
    trainer=CooperativeTrainer(overrides=kw);trainer.add_callback('on_fit_epoch_end',log);trainer.train()
    # Write a positive completion marker only after the trainer returns successfully.
    import csv
    rows=list(csv.DictReader((run/'results.csv').open()))
    if len(rows)==a.epochs and (run/'weights/best.pt').is_file():write_once(run/'complete.json',json.dumps({'epochs':len(rows),'best_sha256':sha(run/'weights/best.pt')})+'\n')
if __name__=='__main__':main()
