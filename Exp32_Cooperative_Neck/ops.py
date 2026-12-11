"""Neck operators. State lives only in local forward arguments/results.
No dependency on Ultralytics for operator unit tests. MAC estimates are for 640 input.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .specs import CH,NECK_CH


def align(x,hw):
    if x.shape[-2:]==hw:return x
    if x.shape[-2]>=hw[0] and x.shape[-1]>=hw[1]:return F.adaptive_avg_pool2d(x,hw)
    return F.interpolate(x,size=hw,mode='nearest')


def project_aligned(op,x,hw):
    # Project before upsampling, pool before projection on downsampling.
    return op(align(x,hw)) if x.shape[-2]>=hw[0] else align(op(x),hw)


def conv(c,d,bias=False):return nn.Conv2d(c,d,1,bias=bias)


class Bridge(nn.Module):
    """One compact source-to-receiver map. No full-width concat."""
    def __init__(self,cj,ci,width=32):
        super().__init__();self.encode=conv(cj,width);self.read=conv(width,ci)
    def forward(self,x,hw):
        if x.shape[-2]>=hw[0]:return self.read(self.encode(align(x,hw)))
        return align(self.read(self.encode(x)),hw)


class EdgeNeck(nn.Module):
    """One synchronous round. Only physically present edges are executed."""
    def __init__(self,edges,channels=NECK_CH,width=32):
        super().__init__();self.edges=tuple(tuple(e) for e in edges)
        assert len(set(self.edges))==len(self.edges) and all(0<=i<3 and 0<=j<3 and i!=j for i,j in self.edges)
        self.maps=nn.ModuleDict({self.key(i,j):Bridge(channels[j],channels[i],width) for i,j in self.edges})
        self.gains=nn.ParameterDict({self.key(i,j):nn.Parameter(torch.tensor(.1)) for i,j in self.edges})
    @staticmethod
    def key(i,j):return f'{i}_{j}'
    def forward(self,xs,mask=None):
        out=list(xs)
        for k,(i,j) in enumerate(self.edges):
            name=self.key(i,j)
            if name not in self.maps:continue
            z=self.maps[name](xs[j],xs[i].shape[-2:])*self.gains[name].tanh().to(xs[i].dtype)
            if mask is not None:z=z*mask[k].to(z.dtype)
            out[i]=out[i]+z
        return out
    def prune(self,mask):
        for (i,j),keep in zip(self.edges,mask):
            if not keep:
                name=self.key(i,j)
                if name in self.maps:del self.maps[name];del self.gains[name]


class Broadcast(nn.Module):
    """Encode AIFI delta once on the coarse grid, then distribute."""
    def __init__(self,width=32,receivers=(0,1)):
        super().__init__();self.enc=conv(256,width);self.receivers=tuple(receivers)
        self.read=nn.ModuleList(conv(width,CH[i]) for i in self.receivers)
        self.gain=nn.Parameter(torch.full((len(self.receivers),),.1))
    def forward(self,xs,delta):
        z=self.enc(delta);out=list(xs)
        for k,i in enumerate(self.receivers):out[i]=xs[i]+self.gain[k].tanh().to(xs[i].dtype)*align(self.read[k](z),xs[i].shape[-2:])
        return out


class Complementary(nn.Module):
    """NR3: predict source code from receiver; send residual, not whole code.
    Stop-grad teacher for L1 prediction; task loss still trains source encoder.
    """
    def __init__(self,width=32,aux_weight=.02):
        super().__init__();self.aux_weight=aux_weight
        self.enc=nn.ModuleList(conv(c,width) for c in NECK_CH)
        self.edges=((0,1),(1,0),(1,2),(2,1))
        self.predictor=nn.ModuleList(conv(width,width,True) for _ in self.edges)
        self.read=nn.ModuleList(conv(width,NECK_CH[i]) for i,j in self.edges)
        self.gain=nn.Parameter(torch.full((len(self.edges),),.1))
    def forward(self,xs):
        hw=xs[1].shape[-2:];z=[project_aligned(e,x,hw) for e,x in zip(self.enc,xs)]
        out=list(xs);loss=[]
        for k,(i,j) in enumerate(self.edges):
            pred=self.predictor[k](z[i]);res=z[j]-pred
            out[i]=out[i]+self.gain[k].tanh().to(xs[i].dtype)*project_aligned(self.read[k],res,xs[i].shape[-2:])
            if self.training and self.aux_weight:loss.append(F.l1_loss(pred.float(),z[j].detach().float()))
        aux=torch.stack(loss).mean()*self.aux_weight if loss else None
        return out,aux


class Continuity(nn.Module):
    """ND1: learned historical-demand prior, plus current Q/K. Null value=0.
    Prior weights start at zero: current query can override history.
    """
    def __init__(self,width=32,use_prior=True):
        super().__init__();self.use_prior=use_prior
        self.enc=nn.ModuleList(conv(c,width) for c in NECK_CH)
        self.q=conv(width,8);self.k=conv(width,8)
        self.read=nn.ModuleList(conv(width,c) for c in NECK_CH)
        self.gain=nn.Parameter(torch.full((3,),.1))
        if use_prior:
            self.prior=nn.ModuleList(conv(3,3,True) for _ in range(3))
            for p in self.prior:nn.init.zeros_(p.weight);nn.init.zeros_(p.bias)
    def forward(self,xs,history=None):
        hw=xs[1].shape[-2:];z=[project_aligned(e,x,hw) for e,x in zip(self.enc,xs)]
        q=[self.q(x).float() for x in z];k=[self.k(x).float() for x in z];out=[]
        for i,x in enumerate(xs):
            ids=[j for j in range(3) if j!=i]
            a=[(q[i]*k[j]).sum(1,keepdim=True)/math.sqrt(8) for j in ids]
            logits=torch.cat([*a,torch.zeros_like(a[0])],1)
            if self.use_prior:
                if history is None:raise ValueError('ND1 requires live D3 demand maps')
                hist=align(history[i],hw).float().clamp_min(1e-6).log()
                logits=logits+self.prior[i](hist.to(z[i].dtype)).float()
            w=logits.softmax(1).to(z[i].dtype)
            r=w[:,0:1]*z[ids[0]]+w[:,1:2]*z[ids[1]]
            out.append(x+self.gain[i].tanh().to(x.dtype)*project_aligned(self.read[i],r,x.shape[-2:]))
        return out


class FineQuery(nn.Module):
    """ND2/ND3: query coarse context only for the fine P3 grid."""
    def __init__(self,contrast=True,width=32):
        super().__init__();self.contrast=contrast
        self.q=conv(72 if contrast else 36,8)
        self.keys=nn.ModuleList(conv(c,8) for c in NECK_CH[1:]);self.vals=nn.ModuleList(conv(c,width) for c in NECK_CH[1:])
        self.read=conv(width,36);self.gain=nn.Parameter(torch.tensor(.1))
    def forward(self,xs):
        x=xs[0];hw=x.shape[-2:]
        qin=torch.cat([x,x-F.avg_pool2d(x,3,1,1,count_include_pad=False)],1) if self.contrast else x
        q=self.q(qin).float();k=[project_aligned(m,z,hw).float() for m,z in zip(self.keys,xs[1:])]
        v=[project_aligned(m,z,hw) for m,z in zip(self.vals,xs[1:])]
        a=[(q*ki).sum(1,keepdim=True)/math.sqrt(8) for ki in k]
        w=torch.cat([*a,torch.zeros_like(a[0])],1).softmax(1).to(v[0].dtype)
        return x+self.gain.tanh().to(x.dtype)*self.read(w[:,0:1]*v[0]+w[:,1:2]*v[1])


class MemoryRead(nn.Module):
    """NC1/2/3: use C3's stage4 memory. NC1 reliability is calibrated in training.
    Receiver weights are task-level trainable mixing coefficients, not hard skip.
    """
    def __init__(self,mode,width=16,aux_weight=.02):
        super().__init__();self.mode=mode;self.aux_weight=aux_weight
        self.read=nn.ModuleList(conv(width,c) for c in NECK_CH)
        self.logits=nn.Parameter(torch.zeros(3,2));self.gain=nn.Parameter(torch.full((3,),.1))
        self.semantic=conv(256,width)
        if mode=='fresh':
            self.probe=nn.ModuleList(conv(c,4) for c in CH)
            self.memprobe=nn.ModuleList(conv(width,4) for _ in CH)
            self.tau=nn.Parameter(torch.zeros(3))
    def forward(self,raw,xs,delta,state):
        if state is None or 'memory' not in state:raise ValueError('NC requires live C3 stage4 memory')
        mem=list(state['memory']);hw=mem[0].shape[-2:];aux=[];reliability=[]
        if self.mode=='fresh':
            for i,(x,m) in enumerate(zip(raw,mem)):
                e=(project_aligned(self.probe[i],x,hw).float()-self.memprobe[i](m).float()).abs().mean(1,keepdim=True)
                reliability.append(torch.exp(-F.softplus(self.tau[i].float())*e).to(m.dtype))
                if self.training and self.aux_weight:
                    exact=state['oracle'][i].float();old=m.detach().float()
                    target=((old-exact).abs().mean(1,keepdim=True)/(exact.abs().mean(1,keepdim=True)+1e-4)).clamp_max(20).log1p()
                    aux.append(F.smooth_l1_loss(e,target))
        else:reliability=[1.,1.,1.]
        # Only NC3 explicitly extends the cached coordinate system with AIFI delta.
        # NC1/2 broadcast semantic innovation separately; do not pretend it is cached.
        sem=project_aligned(self.semantic,delta,hw)
        if self.mode=='delta':mem[2]=mem[2]+sem
        out=[]
        for i,x in enumerate(xs):
            ids=[j for j in range(3) if j!=i];w=self.logits[i].float().softmax(0).to(mem[0].dtype)
            r=w[0]*reliability[ids[0]]*mem[ids[0]]+w[1]*reliability[ids[1]]*mem[ids[1]]
            if self.mode!='delta' and i!=2:r=r+sem
            out.append(x+self.gain[i].tanh().to(x.dtype)*project_aligned(self.read[i],r,x.shape[-2:]))
        return out,torch.stack(aux).mean()*self.aux_weight if aux else None


class JointRouter(nn.Module):
    """NL2: single global MAC budget. Deterministic score-sorted feasible prefix.
    Training evaluates all candidates for STE gradients. Deployment physically prunes.
    The prefix is a feasible heuristic, not an optimal knapsack solver.
    """
    def __init__(self,costs,initial,fraction=.5,weight=.02):
        super().__init__();assert 0<fraction<=1 and min(costs)>0
        self.logits=nn.Parameter(torch.tensor(initial,dtype=torch.float32));self.register_buffer('costs',torch.tensor(costs,dtype=torch.float32))
        self.cap=float(sum(costs)*fraction);self.weight=float(weight)
        if self.cap<max(costs):raise ValueError('Budget must permit any individual candidate')
    def hard(self):
        order=torch.argsort(self.logits.detach().float(),descending=True,stable=True)
        keep=(self.costs.float()[order].cumsum(0)<=self.cap).to(self.logits.dtype)
        return torch.zeros_like(self.logits).scatter(0,order,keep)
    def forward(self):
        h=self.hard()
        if not self.training:return h
        s=self.logits.float().sigmoid().to(h.dtype)
        return h+(s-s.detach())
    def cost_loss(self):return self.weight*(self.logits.float().sigmoid()*self.costs.float()).sum()/self.cap
