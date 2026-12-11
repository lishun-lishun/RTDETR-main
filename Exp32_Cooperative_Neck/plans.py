"""NL1 plan from actual trusted L2 checkpoint; deterministic structural fallback clearly labelled.
Plan does not contain weights. New experiment trains fresh with fixed discovered topology.
"""
import argparse,csv,hashlib,json
from pathlib import Path


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def edges_for(rounds):return {(t,i,j) for t in range(rounds) for i in range(3) for j in range(3) if abs(i-j)==1}


def coverage(edges,rounds,initial=None):
    src=[{i} for i in range(3)] if initial is None else [set(x) for x in initial]
    for t in range(rounds):
        dst=[set(x) for x in src]
        for tt,i,j in edges:
            if t==tt:dst[i]|=src[j]
        src=dst
    return src


def validate_plan(p):
    if not isinstance(p,dict):raise ValueError('NL1/LF0 require an explicit L2 route plan')
    for k,n,rounds in [('stage3',8,4),('stage4',4,2)]:
        e=[tuple(x) for x in p[k]]
        if len(e)!=n or len(set(e))!=n or not set(e)<=edges_for(rounds):raise ValueError(f'Invalid L2 plan {k}')
    e=[tuple(x) for x in p['neck_edges']]
    if len(e)>2 or len(set(e))!=len(e) or not all(0<=i<3 and 0<=j<3 and i!=j for i,j in e):raise ValueError('Invalid NL1 compensation edges')
    return p


def make_plan(s3,s4,source_sha,score_data=None,latency_weight=.1,explicit=None):
    s3=[list(e) for e in s3];s4=[list(e) for e in s4]
    c3=coverage(s3,4);c4=coverage(s4,2);lineage=coverage(s4,2,[c3[0]|c3[1],c3[2],c3[2]])
    all_edges=[(i,j) for i in range(3) for j in range(3) if i!=j]
    ranked=sorted(all_edges,key=lambda e:(e[1] in c4[e[0]],e[0],-e[1]))
    if explicit is not None:chosen=explicit;method='explicit_user_selection'
    elif score_data is not None:
        # Score measurements must come from validation only, against LF0/matched probe.
        if score_data.get('split')!='val' or score_data.get('source_weights_sha256')!=source_sha:raise ValueError('Need matching validation edge probe scores')
        rows=score_data['edges'];scored=[]
        for r in rows:
            e=tuple(r['edge']);assert e in all_edges
            score=float(r['delta_ap_pp'])-latency_weight*float(r['delta_latency_ms']);scored.append((score,e))
        if set(e for _,e in scored)!=set(all_edges) or len(scored)!=6:raise ValueError('Provide all six candidate scores')
        chosen=[e for s,e in sorted(scored,reverse=True) if s>0][:2];method='validation_edge_scores'
    else:
        chosen=[e for e in ranked if e[1] not in c4[e[0]]][:2]
        if not chosen:chosen=[(0,2)] # explicit structural heuristic; not evidence of deficiency
        method='structural_heuristic_NOT_VALIDATED'
    return validate_plan({'stage3':s3,'stage4':s4,'neck_edges':[list(e) for e in chosen],
      'stage4_input_reachability':[sorted(x) for x in c4],'stage3_input_lineage':[sorted(x) for x in lineage],
      'candidate_order':[list(e) for e in ranked],'source_weights_sha256':source_sha,'selection':method,'latency_weight_pp_per_ms':latency_weight})


def main():
    p=argparse.ArgumentParser();p.add_argument('--weights',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--scores',type=Path);p.add_argument('--latency-weight',type=float,default=.1);p.add_argument('--edges',help='Explicit receiver:source indices e.g. 0:2,1:0; none = no-edge control');a=p.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    if a.weights.name!='best.pt':raise ValueError('Select the validation-best checkpoint (best.pt)')
    run=a.weights.resolve().parent.parent;meta=json.loads((run/'launch.json').read_text());rows=list(csv.DictReader((run/'results.csv').open()))
    if meta['exp']!='L2' or meta['neck']!='slim_exp32' or meta['recipe']['epochs']!=150 or len(rows)<150:raise ValueError('Need completed 150-epoch slim L2 run')
    import torch
    ck=torch.load(a.weights,map_location='cpu',weights_only=False) # ONLY own trusted checkpoint
    m=ck.get('ema') or ck['model'];bb=m.model[0]
    if getattr(bb,'variant',None)!='L2':raise ValueError('Checkpoint is not L2')
    stages=[getattr(bb,k).route_report()['selected'] for k in ('stage3','stage4')]
    explicit=[] if a.edges=='none' else [tuple(map(int,x.split(':'))) for x in a.edges.split(',')] if a.edges else None
    plan=make_plan(*stages,sha(a.weights),json.loads(a.scores.read_text()) if a.scores else None,a.latency_weight,explicit)
    plan.update(dataset=run.parent.name,source_data_sha256=meta['source_data_sha256'],resolved_data_sha256=meta['data_sha256'])
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(plan,indent=2)+'\n');print(json.dumps(plan,indent=2))
if __name__=='__main__':main()
