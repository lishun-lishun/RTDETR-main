"""Build NL1 validation score input from six single-edge probes and matched zero-edge NL1.
Use a single common benchmark JSON for all seven checkpoints, same physical GPU.
"""
import argparse,json
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--baseline',type=Path,required=True);p.add_argument('--probes',type=Path,nargs=6,required=True);p.add_argument('--benchmark',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--precision',choices=['float32_b1','float16_b1','float16_b16'],default='float32_b1');a=p.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    base=json.loads(a.baseline.read_text());probes=[json.loads(x.read_text()) for x in a.probes];bench=json.loads(a.benchmark.read_text());rows={x['sha256']:x for x in bench['rows']}
    if base['exp']!='NL1' or base['split']!='val' or base['plan']['neck_edges']!=[]:raise ValueError('Zero-edge NL1 validation result required')
    ref=base['plan'];source=ref['source_weights_sha256'];t0=rows[base['weights_sha256']][a.precision]['median_ms_per_image'];scores=[]
    for v in probes:
        plan=v['plan'];e=plan['neck_edges']
        if v['split']!='val' or v['exp']!='NL1' or len(e)!=1 or any(plan[k]!=ref[k] for k in ('stage3','stage4','source_weights_sha256')) or v['data_sha256']!=base['data_sha256']:raise ValueError('Unmatched single-edge validation probe')
        t=rows[v['weights_sha256']][a.precision]['median_ms_per_image']
        scores.append({'edge':e[0],'delta_ap_pp':100*(v['mAP50:95']-base['mAP50:95']),'delta_latency_ms':t-t0,'weights_sha256':v['weights_sha256']})
    assert set(tuple(v['edge']) for v in scores)=={(i,j) for i in range(3) for j in range(3) if i!=j}
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps({'split':'val','source_weights_sha256':source,'precision':a.precision,'gpu':bench['gpu'],'edges':scores},indent=2)+'\n')
if __name__=='__main__':main()
