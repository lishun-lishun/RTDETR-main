"""Integration against RTDETR-main commit 505e8b7. Existing files untouched except parser registration.
Important: do not name composite child 'backbone': fork predict() interprets that attr specially.
"""
import math
import torch
from torch import nn
from ultralytics.nn.modules.exp28_plus import HRNetRepStarFast
from ultralytics.nn.modules.exp32_demand import HRNetDemandExp32
from ultralytics.nn.modules.conv import Conv
from ultralytics.nn.modules.transformer import AIFI
from Exp32_Demand_Fusion.ops import ExchangeStage,native_features,native_fuse
from .specs import EXPS,CH,NECK_CH,kind
from .ops import (align,project_aligned,conv,Broadcast,Complementary,Continuity,FineQuery,MemoryRead,EdgeNeck,JointRouter)
from .plans import validate_plan


def freeze_stage(stage,selected):
    selected=tuple(tuple(e) for e in selected)
    assert set(selected)<=set(stage.edges) and len(selected)==stage.budget
    with torch.no_grad():
        stage.logits.copy_(torch.tensor([1. if e in selected else -1. for e in stage.edges],device=stage.logits.device,dtype=stage.logits.dtype))
    was_training=stage.training;stage.eval();stage.prune_routes();stage.train(was_training)


class FrozenL2Backbone(HRNetDemandExp32):
    """LF0 matched control: same fixed topology as NL1, native CCFM via YAML."""
    def __init__(self,pretrained=True,plan=None):
        validate_plan(plan)
        super().__init__(pretrained,'L2')
        freeze_stage(self.stage3,plan['stage3']);freeze_stage(self.stage4,plan['stage4'])
        self.plan=plan


def d3_stage4_state(stage,xs):
    """Exact original D3 read with live weights (not diagnostics CPU summaries)."""
    assert stage.kind=='bank' and stage.bank.mode=='null' and stage.schedule==(1,) and len(stage.units)==2
    for t,u in enumerate(stage.units):
        feats=native_features(u,xs)
        if t not in stage.schedule:xs=[torch.relu(x) for x in feats];continue
        bank=stage.bank;hw=feats[1].shape[-2:]
        memory=[project_aligned(e,x,hw) for e,x in zip(bank.enc,feats)]
        qs=[bank.q(m).float() for m in memory];ks=[bank.k(m).float() for m in memory]
        history=[];xs=[]
        for i,x in enumerate(feats):
            ids=[j for j in range(3) if j!=i]
            logits=[(qs[i]*ks[j]).sum(1,keepdim=True)/math.sqrt(8) for j in ids]
            w=torch.cat([*logits,torch.zeros_like(logits[0])],1).float().softmax(1).to(memory[0].dtype)
            r=w[:,0:1]*memory[ids[0]]+w[:,1:2]*memory[ids[1]]
            message=project_aligned(bank.read[i],r,x.shape[-2:])
            xs.append(torch.relu(x+bank.gain[i].tanh().to(x.dtype)*message));history.append(w)
    return xs,{'history':history}


def c3_stage4_state(stage,xs,mode,oracle=False):
    """Exact C3 Stage4 full/delta before read. NC3 adds post-read delta using same factors.
    The cache is an encoding of pre-read features, NOT the final output.
    """
    assert stage.kind=='delta' and stage.refresh==(0,) and len(stage.units)==2
    bank=stage.bank;memory=previous=None
    for t,u in enumerate(stage.units):
        feats=native_features(u,xs);current=bank.aligned(feats)
        memory=bank.encode(current) if t in stage.refresh else bank.update(memory,current,previous)
        previous=current;xs=bank(feats,memory)
    state={'memory':memory}
    if mode=='delta':state['memory']=bank.update(memory,bank.aligned(xs),previous)
    if oracle:
        with torch.no_grad():state['oracle']=[z.detach() for z in bank.encode(bank.aligned(xs))]
    return xs,state


def stage_inputs(bb,x):
    """Mirror audited BaseHRNetV2W18.forward up to stage3."""
    if bb.stem_fused:x=bb.relu(bb.conv2(bb.relu(bb.conv1(x))))
    else:x=bb.relu(bb.bn2(bb.conv2(bb.relu(bb.bn1(bb.conv1(x))))))
    x=bb.layer1(x);f=bb.stage2([bb.transition1[0](x),bb.transition1[1](x)])
    return [f[0],f[1],bb.transition2[2](f[1])]


def stage4_inputs(bb,f):return [bb.p2_fold_to_p3(f[0],f[1]),f[2],bb.transition3[3](f[2])]


def joint_stage(stage,xs,mask=None):
    if mask is None:return stage(xs)
    routes=dict(zip(stage.edges,mask.unbind()))
    for t,u in enumerate(stage.units):
        w={(i,j):routes[t,i,j] for tt,i,j in stage.edges if tt==t}
        xs=native_fuse(u,native_features(u,xs),w)
    return xs


class CooperativeNeck(nn.Module):
    def __init__(self,exp,plan=None):
        super().__init__();self.exp=exp;self.kind=kind(exp);k=self.kind
        # P5 projection and AIFI exactly match slim native YAML, including BN/activation.
        self.proj=nn.ModuleList([nn.Identity() if k=='ND3' and i==0 else Conv(c,256,1,1,None,1,1,False) for i,c in enumerate(CH)])
        self.aifi=AIFI(256,512,8)
        if k=='NR2':self.op=Broadcast()
        elif k=='NR3':self.op=Complementary(aux_weight=0. if exp.endswith('_noaux') else .02)
        elif k=='NL1':self.op=EdgeNeck(plan['neck_edges'])
        elif k=='NL2':self.op=EdgeNeck([(i,j) for i in range(3) for j in range(3) if i!=j])
        elif k=='NL3':self.op=EdgeNeck([(0,2)])
        elif k=='ND1':self.op=Continuity(use_prior=not exp.endswith('_noprior'))
        elif k in ('ND2','ND3'):
            self.op=FineQuery(contrast=k=='ND2')
            if k=='ND3':self.detail=Conv(36,28,3,1);self.semantic=Conv(36,192,1)
        elif k.startswith('NC'):
            self.op=MemoryRead({'NC1':'fresh','NC2':'reuse','NC3':'delta'}[k],aux_weight=0. if exp.endswith('_noaux') else .02)
        elif k!='NR1':raise ValueError(exp)

    def switch_to_deploy(self):
        # Explicitly fuse even if fork is_fused() skips its generic pass.
        from torch.nn.utils.fusion import fuse_conv_bn_eval
        self.eval()
        for m in self.modules():
            if isinstance(m,Conv) and hasattr(m,'bn'):
                m.conv=fuse_conv_bn_eval(m.conv,m.bn);del m.bn;m.forward=m.forward_fuse

    def forward(self,raw,state=None,mask=None):
        p5=self.proj[2](raw[2]);g=self.aifi(p5);xs=[raw[0],raw[1],g];aux=None
        delta=g-p5 if self.kind=='NR2' or self.kind.startswith('NC') else None
        k=self.kind
        if k=='NR1':pass
        elif k=='NR2':xs=self.op(xs,delta)
        elif k=='NR3':xs,aux=self.op(xs)
        elif k in ('NL1','NL2','NL3'):xs=self.op(xs,mask)
        elif k=='ND1':xs=self.op(xs,None if state is None else state['history'])
        elif k in ('ND2','ND3'):
            xs[0]=self.op(xs)
            if k=='ND3':xs[0]=torch.cat([raw[0],self.detail(raw[0]),self.semantic(xs[0])],1)
        else:xs,aux=self.op(raw,xs,delta,state)
        return [self.proj[0](xs[0]),self.proj[1](xs[1]),xs[2]],aux


class CooperativeBackboneNeck(nn.Module):
    """One explicit compound layer, with three 256ch outputs for HRNetFeature.
    No forward hooks for feature state, no persistent activation graph.
    """
    def __init__(self,pretrained=True,exp='NR1',plan=None,budget_fraction=.5):
        super().__init__();assert exp in EXPS and exp!='LF0'
        self.exp=exp;self.variant=EXPS[exp][0];self.neck_id=exp;self.out_channels=[256]*3;self.out_strides=[8,16,32]
        k=kind(exp)
        if k=='NL1':self.bb=FrozenL2Backbone(pretrained,plan)
        elif self.variant=='R0':self.bb=HRNetRepStarFast(pretrained)
        else:self.bb=HRNetDemandExp32(pretrained,self.variant)
        self.neck=CooperativeNeck(exp,plan);self.joint_frozen=False;self.joint_selected=None
        if k=='NL2':
            costs=[];initial=[]
            for s,channels,hw in [(self.bb.stage3,(18,36,72),(160,80,40)),(self.bb.stage4,CH,(80,40,20))]:
                initial+=s.logits.detach().tolist()
                for t,i,j in s.edges:costs.append((hw[j] if j>i else hw[i])**2*channels[i]*channels[j]*(1 if j>i else 9)/1e6)
                # Joint controller owns the only trainable route logits. Keep units intact.
                del s.logits;del s.edge_cost;s.kind='fixed';s.frozen=True
            self.n3=len(self.bb.stage3.edges);self.n4=len(self.bb.stage4.edges)
            for i,j in self.neck.op.edges:
                costs.append(min((80,40,20)[i],(80,40,20)[j])**2*32*(NECK_CH[i]+NECK_CH[j])/1e6);initial.append(-.001)
            self.joint=JointRouter(costs,initial,budget_fraction)

    def forward(self,x):
        k=kind(self.exp);state=mask=None
        if k=='NL2' and not self.joint_frozen:
            mask=self.joint();f=joint_stage(self.bb.stage3,stage_inputs(self.bb,x),mask[:self.n3]);raw=joint_stage(self.bb.stage4,stage4_inputs(self.bb,f),mask[self.n3:self.n3+self.n4]);mask=mask[self.n3+self.n4:]
        elif k=='ND1' and self.neck.op.use_prior:
            f=self.bb.stage3(stage_inputs(self.bb,x));raw,state=d3_stage4_state(self.bb.stage4,stage4_inputs(self.bb,f))
        elif k.startswith('NC'):
            f=self.bb.stage3(stage_inputs(self.bb,x));raw,state=c3_stage4_state(self.bb.stage4,stage4_inputs(self.bb,f),self.neck.op.mode,oracle=self.training and self.neck.op.mode=='fresh' and bool(self.neck.op.aux_weight))
        else:raw=self.bb(x)
        out,_=self.neck(raw,state,mask)
        return out

    @torch.no_grad()
    def route_report(self):
        if kind(self.exp)!='NL2':return None
        if self.joint_frozen:return self.joint_selected
        m=self.joint.hard().bool().cpu().tolist();c=self.joint.costs.float().cpu().tolist()
        return {'stage3':[e for e,h in zip(self.bb.stage3.edges,m[:self.n3]) if h],
                'stage4':[e for e,h in zip(self.bb.stage4.edges,m[self.n3:self.n3+self.n4]) if h],
                'neck':[e for e,h in zip(self.neck.op.edges,m[self.n3+self.n4:]) if h],
                'estimated_mac_m':sum(v for v,h in zip(c,m) if h),'cap_mac_m':self.joint.cap,'active':sum(m),'candidates':len(m),'frozen':False}

    @torch.no_grad()
    def prune_joint(self):
        if kind(self.exp)!='NL2' or self.joint_frozen:return
        if self.training:raise RuntimeError('Eval required before pruning')
        self.joint_selected=self.route_report();self.joint_selected['frozen']=True
        m=self.joint.hard().bool().cpu().tolist()
        for s,keep in [(self.bb.stage3,m[:self.n3]),(self.bb.stage4,m[self.n3:self.n3+self.n4])]:
            for (t,i,j),h in zip(s.edges,keep):
                if not h:s.units[t].fuse_layers[i][j]=None
        self.neck.op.prune(m[self.n3+self.n4:]);del self.joint;self.joint_frozen=True

    def switch_to_deploy(self):
        self.eval();self.prune_joint()
        for s in (self.bb.stage3,self.bb.stage4):
            if isinstance(s,ExchangeStage):s.prune_routes()
        self.bb.switch_to_deploy()
