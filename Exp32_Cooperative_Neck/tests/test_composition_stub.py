"""EXPLICIT test double for fork Backbone/Conv/AIFI integration.
Uses exact upstream ExchangeStage/FeatureBank from an argument (verified git blob).
Does not exercise real RT-DETR parser/Decoder, CUDA, AMP or real Backbone deploy.
Run in an isolated process: python -m ...tests.test_composition_stub --upstream-ops PATH
"""
import argparse,copy,hashlib,importlib.util,sys,types
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F


def module(name):
    m=types.ModuleType(name);m.__path__=[];sys.modules[name]=m;return m


def main():
    p=argparse.ArgumentParser();p.add_argument('--upstream-ops',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);torch.manual_seed(0)
    b=a.upstream_ops.read_bytes();assert hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()=='f70fb59b23303c0b63bf1e301d1b48d68ea546f1'
    module('Exp32_Demand_Fusion');spec=importlib.util.spec_from_file_location('Exp32_Demand_Fusion.ops',a.upstream_ops);up=importlib.util.module_from_spec(spec);sys.modules[spec.name]=up;spec.loader.exec_module(up)
    for n in ('ultralytics','ultralytics.nn','ultralytics.nn.modules','ultralytics.nn.modules.exp28_plus','ultralytics.nn.modules.exp32_demand','ultralytics.nn.modules.conv','ultralytics.nn.modules.transformer'):module(n)
    class Conv(nn.Module):
        def __init__(self,c,d,k=1,s=1,p=None,g=1,dilation=1,act=True):
            super().__init__();self.conv=nn.Conv2d(c,d,k,s,k//2,bias=False);self.bn=nn.BatchNorm2d(d);self.act=nn.SiLU() if act else nn.Identity()
        def forward(self,x):return self.act(self.bn(self.conv(x)))
        def forward_fuse(self,x):return self.act(self.conv(x))
    class AIFI(nn.Module):
        def __init__(self,c,cm,heads):super().__init__();self.linear=nn.Conv2d(c,c,1)
        def forward(self,x):return x+self.linear(x)
    class Unit(nn.Module):
        def __init__(self,ch):
            super().__init__();self.branches=nn.ModuleList(nn.Sequential(nn.Conv2d(c,c,1),nn.ReLU()) for c in ch);self.fuse_layers=nn.ModuleList(nn.ModuleList(None if abs(i-j)!=1 else nn.Sequential(nn.Conv2d(ch[j],ch[i],1 if j>i else 3,1 if j>i else 2,0 if j>i else 1),nn.BatchNorm2d(ch[i])) for j in range(len(ch))) for i in range(len(ch)))
        def forward(self,x):return up.native_fuse(self,up.native_features(self,x))
        def switch_to_deploy(self):pass
    class Fold(nn.Module):
        def __init__(self):super().__init__();self.p=nn.Conv2d(18,36,1)
        def forward(self,x,y):return torch.relu(y+self.p(F.avg_pool2d(x,2)))
    class HRNetRepStarFast(nn.Module):
        def __init__(self,pretrained=True):
            super().__init__();self.stem_fused=False;self.relu=nn.ReLU();self.conv1=nn.Conv2d(3,64,3,2,1);self.bn1=nn.BatchNorm2d(64);self.conv2=nn.Conv2d(64,64,3,2,1);self.bn2=nn.BatchNorm2d(64);self.layer1=nn.Conv2d(64,256,1)
            self.transition1=nn.ModuleList([nn.Conv2d(256,18,1),nn.Conv2d(256,36,3,2,1)]);self.stage2=nn.Sequential(Unit((18,36)))
            self.transition2=nn.ModuleList([None,None,nn.Conv2d(36,72,3,2,1)]);self.stage3=nn.Sequential(*[Unit((18,36,72)) for _ in range(4)])
            self.transition3=nn.ModuleList([None,None,None,nn.Conv2d(72,144,3,2,1)]);self.p2_fold_to_p3=Fold();self.stage4=nn.Sequential(Unit((36,72,144)),Unit((36,72,144)))
        def forward(self,x):
            from Exp32_Cooperative_Neck.model import stage_inputs,stage4_inputs
            return self.stage4(stage4_inputs(self,self.stage3(stage_inputs(self,x))))
        def switch_to_deploy(self):pass
    class HRNetDemandExp32(HRNetRepStarFast):
        def __init__(self,pretrained=True,variant='L2'):
            super().__init__(pretrained);self.variant=variant
            for name,ch,hw,s in [('stage3',(18,36,72),(160,80,40),0),('stage4',(36,72,144),(80,40,20),1)]:
                args={'L2':dict(kind='route',budget=8 if not s else 4,cost_weight=.02),'D3':dict(kind='bank',schedule=(3,) if not s else (1,),mode='null'),'C3':dict(kind='delta',refresh=(0,2) if not s else (0,))}[variant]
                setattr(self,name,up.ExchangeStage(getattr(self,name),ch,hw,**args))
    sys.modules['ultralytics.nn.modules.conv'].Conv=Conv;sys.modules['ultralytics.nn.modules.transformer'].AIFI=AIFI
    sys.modules['ultralytics.nn.modules.exp28_plus'].HRNetRepStarFast=HRNetRepStarFast;sys.modules['ultralytics.nn.modules.exp32_demand'].HRNetDemandExp32=HRNetDemandExp32
    from Exp32_Cooperative_Neck.model import CooperativeBackboneNeck,FrozenL2Backbone,d3_stage4_state,c3_stage4_state,stage_inputs,stage4_inputs
    from Exp32_Cooperative_Neck.specs import EXPS,PLAN_REQUIRED
    from Exp32_Cooperative_Neck.tests.test_ops import plan
    x=torch.randn(2,3,64,64)
    for e in EXPS:
        m=FrozenL2Backbone(False,plan()) if e=='LF0' else CooperativeBackboneNeck(False,e,plan() if e in PLAN_REQUIRED else None)
        aux=[];h=m.neck.register_forward_hook(lambda mod,inp,out:aux.append(out[1])) if e!='LF0' else None
        y=m(x);loss=sum(t.square().mean() for t in y)+sum(v for v in aux if v is not None)
        if e=='NL2':loss=loss+m.joint.cost_loss()
        loss.backward()
        if h:h.remove()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
        assert [z.shape for z in y]==[(2,c,64//s,64//s) for c,s in zip((36,72,144) if e=='LF0' else (256,256,256),(8,16,32))]
        m.eval()
        with torch.no_grad():
            if e.startswith('ND1') or e.startswith('NC'):
                bb=m.bb;f=stage4_inputs(bb,bb.stage3(stage_inputs(bb,x)));native=bb.stage4(f)
                z,state=d3_stage4_state(bb.stage4,f) if e.startswith('ND1') else c3_stage4_state(bb.stage4,f,m.neck.op.mode)
                for u,v in zip(native,z):torch.testing.assert_close(u,v,rtol=0,atol=0)
            y=m(x)
            if e=='ND3':torch.testing.assert_close(y[0][:,:36],m.bb(x)[0],rtol=0,atol=0)
            m(x*1.4);z=m(x)
            for u,v in zip(y,z):torch.testing.assert_close(u,v,rtol=0,atol=0)
            c=copy.deepcopy(m).eval()
            if e!='LF0':c.switch_to_deploy();c.neck.switch_to_deploy();c.neck.switch_to_deploy()
            else:c.switch_to_deploy()
            for u,v in zip(y,c(x)):torch.testing.assert_close(u,v,rtol=1e-5,atol=1e-6)
        print('STUB PASS',e)
    print('22 composition test-double variants PASS with exact upstream ops; NOT full-fork validation.')
if __name__=='__main__':main()
