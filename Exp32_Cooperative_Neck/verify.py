"""Real fork integration test, no formal training. Demo plan only for NL1/LF0 smoke."""
import argparse,copy,gc,json,tempfile
from pathlib import Path
import torch
from .specs import EXPS,PLAN_REQUIRED
from .prepare_configs import make_cfg,source_cfg
from .plans import make_plan
import ultralytics.nn.tasks  # noqa: F401 - avoid circular import when verify runs before ultralytics
from .model import CooperativeBackboneNeck,d3_stage4_state,c3_stage4_state,stage_inputs,stage4_inputs
from Exp32_Demand_Fusion.ops import ExchangeStage
from Exp32_Demand_Fusion.verify import first_tensor,assert_prediction_set,assert_outputs


def demo_plan():
    s3=[(t,i,j) for t in (1,3) for i in range(3) for j in range(3) if abs(i-j)==1]
    s4=[(1,i,j) for i in range(3) for j in range(3) if abs(i-j)==1]
    return make_plan(s3,s4,'SYNTHETIC_SMOKE_ONLY',explicit=[(0,2),(1,0)])


def main():
    p=argparse.ArgumentParser();p.add_argument('--exp',choices=[*EXPS,'all'],default='all');p.add_argument('--device',default='cuda:0');p.add_argument('--imgsz',type=int,default=160);p.add_argument('--backward',action='store_true');p.add_argument('--plan',type=Path);a=p.parse_args()
    assert a.imgsz>=128 and a.imgsz%32==0
    torch.backends.cudnn.allow_tf32=False
    from .install import audit
    audit()
    from .trainer import build_paired
    from ultralytics.utils.torch_utils import ModelEMA
    plan=json.loads(a.plan.read_text()) if a.plan else demo_plan()
    if not a.plan:print('NL1/LF0 use synthetic route plan for smoke ONLY; not a training plan')
    for exp in EXPS if a.exp=='all' else [a.exp]:
        torch.manual_seed(0);d=make_cfg(source_cfg(),exp,plan if exp in PLAN_REQUIRED else None);d['backbone'][0][3][0]=False
        m=build_paired(d,nc=1,verbose=False).to(a.device).eval();bb=m.model[0];x=torch.randn(2,3,a.imgsz,a.imgsz,device=a.device)
        with torch.no_grad():
            f=bb(x);expected_ch=(256,256,256) if isinstance(bb,CooperativeBackboneNeck) else (36,72,144)
            assert [tuple(z.shape) for z in f]==[(2,c,a.imgsz//s,a.imgsz//s) for c,s in zip(expected_ch,(8,16,32))]
            assert torch.isfinite(first_tensor(m(x))).all()
            if exp=='ND3':torch.testing.assert_close(f[0][:,:36],bb.bb(x)[0],rtol=0,atol=0)
            if isinstance(bb,CooperativeBackboneNeck) and (exp.startswith('ND1') or exp.startswith('NC')):
                u=bb.bb;inp=stage4_inputs(u,u.stage3(stage_inputs(u,x)))
                native=u.stage4(inp)
                if exp.startswith('ND1'):state_out,_=d3_stage4_state(u.stage4,inp)
                else:state_out,_=c3_stage4_state(u.stage4,inp,bb.neck.op.mode)
                assert_outputs(native,state_out,rtol=1e-6,atol=1e-7)
        if a.backward:
            m.train();ema=ModelEMA(m);optimizer=torch.optim.AdamW(m.parameters(),lr=1e-4);amp=a.device.startswith('cuda');scaler=torch.cuda.amp.GradScaler(enabled=amp,init_scale=32.)
            new={n:p for n,p in m.named_parameters() if '.neck.op.' in n or '.neck.detail.' in n or '.neck.semantic.' in n or '.joint.logits' in n}
            old={n:p.detach().clone() for n,p in new.items()};nonzero=set()
            for empty in (False,False,True):
                optimizer.zero_grad(set_to_none=True)
                b={'img':x,'batch_idx':torch.empty(0,device=a.device) if empty else torch.tensor([0.,1.],device=a.device),'cls':torch.empty((0,1),device=a.device) if empty else torch.zeros((2,1),device=a.device),'bboxes':torch.empty((0,4),device=a.device) if empty else torch.tensor([[.5,.5,.05,.05],[.3,.4,.03,.03]],device=a.device)}
                with torch.autocast(device_type='cuda' if amp else 'cpu',dtype=torch.float16 if amp else torch.bfloat16,enabled=amp):loss,items=m.loss(b)
                assert torch.isfinite(loss);scaler.scale(loss).backward();scaler.unscale_(optimizer)
                assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
                for n,p in new.items():
                    if p.grad is not None and p.grad.count_nonzero():nonzero.add(n)
                scaler.step(optimizer);scaler.update();ema.update(m)
            for n in nonzero:assert not torch.equal(new[n],old[n]),f'{exp} unchanged {n}'
            missing=set(new)-nonzero
            # NL2 inactive route maps can have zero task gradients by definition; router must learn.
            if exp=='NL2':
                assert any(n.endswith('.joint.logits') for n in nonzero)
                assert all('.neck.op.maps.' in n or '.neck.op.gains.' in n for n in missing),missing
            else:assert not missing,(exp,missing)
            print(exp,'new gradient coverage',len(nonzero),'/',len(new),'inactive candidates',sorted(missing))
            del optimizer,ema,old,new
        m.eval();bb=m.model[0]
        with torch.no_grad():
            expected=first_tensor(m(x));second=first_tensor(m(x*0.7));assert_outputs(expected,first_tensor(m(x)),rtol=1e-6,atol=1e-7)
            pruned=copy.deepcopy(m).eval();root=pruned.model[0]
            if isinstance(root,CooperativeBackboneNeck):root.prune_joint()
            for s in pruned.modules():
                if isinstance(s,ExchangeStage):s.prune_routes()
            assert_outputs(expected,first_tensor(pruned(x)),rtol=1e-5,atol=1e-6)
            if exp=='NL2':
                report=root.route_report();assert report['estimated_mac_m']<=report['cap_mac_m']+1e-5 and not hasattr(root,'joint')
            fused=pruned.fuse().eval();assert_prediction_set(expected,first_tensor(fused(x)))
            fused.fuse().eval();assert_prediction_set(expected,first_tensor(fused(x)))
            with tempfile.TemporaryDirectory() as td:
                path=Path(td)/'trusted_local.pt';torch.save({'model':fused.cpu()},path)
                r=torch.load(path,map_location=a.device,weights_only=False)['model'].eval()
                assert_prediction_set(expected,first_tensor(r(x)))
        print(f'PASS {exp}: train params {sum(p.numel() for p in m.parameters())}, deploy params {sum(p.numel() for p in fused.parameters())}, backward={a.backward}',flush=True)
        del m,pruned,fused,r,x,expected,second,f;gc.collect()
        if torch.cuda.is_available():torch.cuda.empty_cache()
if __name__=='__main__':main()
