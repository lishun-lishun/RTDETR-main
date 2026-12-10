"""Stage-local demand exchange, static-budget routing, incremental memory.
No external state, no global hooks, no tensor graph cached on modules.
"""
import math
import torch
from torch import nn
import torch.nn.functional as F


def align(x, hw):
    if x.shape[-2:] == hw:
        return x
    if x.shape[-2] >= hw[0] and x.shape[-1] >= hw[1]:
        return F.adaptive_avg_pool2d(x, hw)
    return F.interpolate(x, size=hw, mode='nearest')


class FeatureBank(nn.Module):
    """Common middle grid; each source encoded once, excluding self from reads.
    Queries and keys share projections across sources. Null is a zero value/logit.
    Dense computation, not a conditional execution kernel.
    """
    def __init__(self, channels, width=16, mode='null', rank=0):
        super().__init__()
        assert len(channels)==3 and mode in ('mean','query','null')
        self.mode, self.width, self.rank = mode, width, rank
        self.enc = nn.ModuleList(nn.Conv2d(c,width,1) for c in channels)
        self.read = nn.ModuleList(nn.Conv2d(width,c,1,bias=False) for c in channels)
        self.gain = nn.Parameter(torch.full((3,),0.1))
        if mode != 'mean':
            self.q = nn.Conv2d(width,8,1,bias=False)
            self.k = nn.Conv2d(width,8,1,bias=False)
        self.delta = nn.ModuleList()
        if rank:
            for c in channels:
                self.delta.append(nn.Sequential(nn.Conv2d(c,rank,1,bias=False),nn.Conv2d(rank,width,1,bias=False)))
            # Initialize the factorization from the full encoder's leading SVD components.
            # Both factors receive gradients; no double-zero initialization.
            with torch.no_grad():
                for e,d in zip(self.enc,self.delta):
                    u,s,vh=torch.linalg.svd(e.weight[:,:,0,0].float(),full_matrices=False)
                    r=min(rank,len(s)); root=s[:r].sqrt()
                    d[0].weight.zero_(); d[1].weight.zero_()
                    d[0].weight[:r,:,0,0].copy_(root[:,None]*vh[:r])
                    d[1].weight[:,:r,0,0].copy_(u[:,:r]*root[None,:])

    def aligned(self, xs):
        hw=xs[1].shape[-2:]
        return [align(x,hw) for x in xs]

    def encode(self, a):
        return [e(x) for e,x in zip(self.enc,a)]

    def update(self, memory, current, previous):
        if not self.rank:
            raise RuntimeError('incremental mapper not configured')
        return [m+d(x-y) for m,d,x,y in zip(memory,self.delta,current,previous)]

    def forward(self, xs, memory=None, diagnostics=None):
        # CFUR deliberately uses mean reads, avoiding additional current-query encoding.
        if memory is None:
            hw=xs[1].shape[-2:]
            # For DSFB, reduce fine maps before projection, and project coarse maps
            # before upsampling to avoid expanding wide coarse tensors.
            memory=[e(align(x,hw)) if x.shape[-2]>=hw[0] else align(e(x),hw) for e,x in zip(self.enc,xs)]
        if self.mode!='mean':
            qs=[self.q(m).float() for m in memory]; ks=[self.k(m).float() for m in memory]
        out=[]
        for i,x in enumerate(xs):
            ids=[j for j in range(3) if j!=i]
            if self.mode=='mean':
                r=(memory[ids[0]]+memory[ids[1]])*0.5
            else:
                logits=[(qs[i]*ks[j]).sum(1,keepdim=True)/math.sqrt(8) for j in ids]
                if self.mode=='null': logits.append(torch.zeros_like(logits[0]))
                # FP32 softmax for stable AMP; cast back before multiply.
                w=torch.cat(logits,1).float().softmax(1).to(memory[0].dtype)
                r=w[:,0:1]*memory[ids[0]]+w[:,1:2]*memory[ids[1]]
                if diagnostics is not None:
                    diagnostics.append({"receiver":i,"sources":ids,"mean_weights":w.float().mean((0,2,3)).detach().cpu().tolist(),"null_top1_fraction":float((w.argmax(1)==2).float().mean()) if self.mode=="null" else None})
            hw=x.shape[-2:]
            message=self.read[i](align(r,hw)) if hw[0]<r.shape[-2] else align(self.read[i](r),hw)
            out.append(torch.relu(x+self.gain[i].tanh().to(x.dtype)*message))
        return out


def native_features(unit,xs):
    return [b(x) for b,x in zip(unit.branches,xs)]


def native_fuse(unit, feats, weights=None):
    """Same addition order as fork, but no in-place ReLU. weights keyed by (i,j)."""
    out=[]
    for i,x in enumerate(feats):
        y=x
        for j in range(len(feats)):
            op=unit.fuse_layers[i][j]
            if op is None or i==j: continue
            z=op(feats[j])
            if j>i: z=F.interpolate(z,size=x.shape[-2:],mode='nearest')
            if weights is not None: z=z*weights[i,j].to(z.dtype)
            y=y+z
        out.append(torch.relu(y))
    return out


def clear_edges(unit):
    for row in unit.fuse_layers:
        for j in range(len(row)): row[j]=None


class ExchangeStage(nn.Module):
    """Wrap the original stage without changing branch blocks or their ordering.
    Schedule indices are zero based. LSR masks are task-level, not image-level.
    CFUR memory and aligned snapshots are local variables, reset every forward.
    """
    def __init__(self, units, channels, grid_hw, kind, schedule=(), mode='null',
                 width=16, budget=0, rank=4, refresh=(), cost_weight=0.0):
        super().__init__()
        self.units=nn.ModuleList(list(units)); self.kind=kind
        self.schedule=tuple(schedule); self.refresh=tuple(refresh)
        self.budget=int(budget); self.cost_weight=float(cost_weight); self.frozen=False
        self.edges=tuple((t,i,j) for t,u in enumerate(self.units)
                         for i,row in enumerate(u.fuse_layers) for j,op in enumerate(row) if op is not None and i!=j)
        self.selected=()
        if kind=='fixed':
            for t,u in enumerate(self.units):
                if t not in self.schedule: clear_edges(u)
        elif kind in ('bank','full','hold','delta'):
            for u in self.units: clear_edges(u)
            self.bank=FeatureBank(channels,width,mode=mode if kind=='bank' else 'mean',rank=rank if kind=='delta' else 0)
            if kind in ('hold','delta') and (not self.refresh or self.refresh[0]!=0):
                raise ValueError('CFUR must refresh at round 0')
        elif kind=='route':
            assert 0<self.budget<=len(self.edges)
            # Deterministic initial ranking, tiny differences only.
            initial=torch.linspace(.001,-.001,len(self.edges))
            # Start from a late/evenly-spaced schedule, then let ranking learn.
            rounds=max(1,self.budget//4)
            preferred={round((k+1)*len(self.units)/rounds)-1 for k in range(rounds)}
            initial+=torch.tensor([.002 if t in preferred else 0. for t,_,_ in self.edges])
            self.logits=nn.Parameter(initial)
            costs=[]
            for t,i,j in self.edges:
                # MACs of adjacent native map (ignores interpolation/memory).
                hw=grid_hw[j] if j>i else grid_hw[i]
                costs.append(hw*hw*channels[i]*channels[j]*(1 if j>i else 9))
            c=torch.tensor(costs,dtype=torch.float32)
            self.register_buffer('edge_cost',c/c.mean())
        else: raise ValueError(kind)

    def __iter__(self):
        return iter(self.units)

    def hard_mask(self):
        # Sorting is deterministic for ties (stable order of canonical edge list).
        indices=torch.argsort(self.logits.float(),descending=True,stable=True)[:self.budget]
        return torch.zeros_like(self.logits).scatter(0,indices,1)

    def routing_cost(self):
        if self.kind!='route' or self.frozen: return None
        # Cost-aware soft ranking surrogate; exact hard budget enforced in forward.
        return self.cost_weight*(self.logits.float().softmax(0)*self.edge_cost.float()).sum()

    @torch.no_grad()
    def route_report(self):
        if self.kind!='route': return None
        if self.frozen: chosen=list(self.selected)
        else: chosen=[e for e,m in zip(self.edges,self.hard_mask().cpu().tolist()) if m]
        return {'budget':self.budget,'candidates':len(self.edges),'selected':chosen,
                'frozen':self.frozen,'logits':None if self.frozen else self.logits.detach().float().cpu().tolist()}

    @torch.no_grad()
    def prune_routes(self):
        if self.kind!='route' or self.frozen: return
        if self.training: raise RuntimeError('prune_routes requires eval mode')
        self.selected=tuple(e for e,m in zip(self.edges,self.hard_mask().cpu().tolist()) if m)
        keep=set(self.selected)
        for t,i,j in self.edges:
            if (t,i,j) not in keep: self.units[t].fuse_layers[i][j]=None
        del self.logits
        del self.edge_cost
        self.frozen=True

    def switch_to_deploy(self):
        # Fork invokes recursively; make this idempotent through the native units.
        self.eval()
        self.prune_routes()
        for unit in self.units: unit.switch_to_deploy()

    def forward(self,xs,diagnostics=None):
        route=None
        if self.kind=='route' and not self.frozen:
            hard=self.hard_mask()
            if self.training:
                soft=self.logits.float().sigmoid().to(hard.dtype)
                mask=hard+(soft-soft.detach())
            else: mask=hard
            route=dict(zip(self.edges,mask.unbind()))
        memory=previous=None
        for t,u in enumerate(self.units):
            feats=native_features(u,xs)
            if self.kind in ('fixed','route'):
                weights=None if route is None else {(i,j):route[t,i,j] for tt,i,j in self.edges if tt==t}
                xs=native_fuse(u,feats,weights)
            elif self.kind=='bank':
                if t in self.schedule:
                    read=[] if diagnostics is not None else None
                    xs=self.bank(feats,diagnostics=read)
                    if diagnostics is not None:diagnostics.append({"round":t,"kind":"bank","reads":read})
                else:xs=[torch.relu(x) for x in feats]
            else:
                if self.kind=='full' or t in self.refresh:
                    current=self.bank.aligned(feats)
                    memory=self.bank.encode(current)
                    previous=current if self.kind=='delta' else None
                elif self.kind=='delta':
                    current=self.bank.aligned(feats)
                    memory=self.bank.update(memory,current,previous)
                    previous=current
                # hold: no encoder or alignment on non-keyframes.
                if diagnostics is not None:
                    # Expensive oracle: only enabled by separate diagnostic run.
                    exact=self.bank.encode(self.bank.aligned(feats))
                    err=[float((m.float()-e.float()).norm()/e.float().norm().clamp_min(1e-8)) for m,e in zip(memory,exact)]
                    diagnostics.append({"round":t,"kind":self.kind,"refresh":self.kind=="full" or t in self.refresh,"relative_bank_l2":err})
                xs=self.bank(feats,memory)
        return xs
