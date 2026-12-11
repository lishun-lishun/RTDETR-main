"""One audited slim source. NL1/LF0 have route-plan-specific configs, never overwritten."""
import argparse,copy,hashlib,json,os,tempfile
from pathlib import Path
import yaml
from .specs import EXPS,PLAN_REQUIRED,SLIM
from .plans import validate_plan
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write_once(p,text):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():
        if p.read_text(encoding='utf-8')!=text:raise RuntimeError(f'Different existing file: {p}')
        return
    with tempfile.NamedTemporaryFile(dir=p.parent,delete=False) as t:t.write(text.encode('utf-8'));tmp=Path(t.name)
    try:
        try:os.link(tmp,p)
        except FileExistsError:
            if p.read_text(encoding='utf-8')!=text:raise RuntimeError(f'Concurrent config mismatch {p}')
        except PermissionError:
            try:
                with open(p,'xb') as dst:dst.write(text.encode('utf-8'))
            except FileExistsError:
                if p.read_text(encoding='utf-8')!=text:raise RuntimeError(f'Concurrent config mismatch {p}')
    finally:
        if tmp.exists():tmp.unlink()


def source_cfg():
    d=yaml.safe_load((ROOT/SLIM).read_text())
    assert set(d)<= {'nc','scales','backbone','head'} and len(d['backbone'])==4
    assert d['backbone'][0]==[-1,1,'HRNetRepStarFast',[True]]
    assert [x[3] for x in d['head'] if x[2]=='AIFI']==[[512,8]]
    assert [x[1] for x in d['head'] if x[2]=='RepC3']==[2]*4
    assert d['head'][-1]==[[15,18,21],1,'RTDETRDecoder',['nc',256,300,4,8,3]]
    return d


def make_cfg(base,exp,plan=None,fraction=.5):
    d=copy.deepcopy(base)
    if exp in PLAN_REQUIRED:validate_plan(plan)
    elif plan is not None:raise ValueError('Plan belongs to NL1/LF0 only')
    if exp=='LF0':d['backbone'][0]=[-1,1,'FrozenL2Backbone',[True,plan]]
    else:
        d['backbone'][0]=[-1,1,'CooperativeBackboneNeck',[True,exp,plan,float(fraction)]]
        d['head']=[[[1,2,3],1,'RTDETRDecoder',copy.deepcopy(base['head'][-1][3])]]
    return d


def config_id(exp,plan=None,fraction=.5):
    if exp in PLAN_REQUIRED:return exp+'_'+hashlib.sha256(json.dumps(validate_plan(plan),sort_keys=True).encode()).hexdigest()[:10]
    return exp+(f'_budget{fraction:.6g}' if exp=='NL2' else '')


def build(exp,plan=None,fraction=.5):
    if exp!='NL2' and fraction!=.5:raise ValueError('Budget fraction is NL2 only')
    from .install import audit
    audit();base=source_cfg();key=config_id(exp,plan,fraction);path=HERE/'configs'/f'{key}.yaml';d=make_cfg(base,exp,plan,fraction)
    write_once(path,yaml.safe_dump(d,sort_keys=False));write_once(path.with_suffix('.json'),json.dumps({'exp':exp,'backbone':EXPS[exp][0],'source':SLIM,'source_sha256':sha(ROOT/SLIM),'yaml_sha256':sha(path),'plan':plan,'budget_fraction':fraction,'loss':'native + explicit mechanism auxiliary only'},indent=2)+'\n')
    return path


def main():
    p=argparse.ArgumentParser();p.add_argument('--exp',choices=[*EXPS,'all'],default='all');p.add_argument('--plan',type=Path);p.add_argument('--budget-fraction',type=float,default=.5);a=p.parse_args()
    plan=json.loads(a.plan.read_text()) if a.plan else None
    for e in EXPS if a.exp=='all' else [a.exp]:
        if e in PLAN_REQUIRED and plan is None:
            if a.exp!='all':p.error('This experiment requires --plan')
            print('PENDING ACTUAL L2 PLAN:',e);continue
        print(build(e,plan if e in PLAN_REQUIRED else None,a.budget_fraction if e=='NL2' else .5))
if __name__=='__main__':main()
