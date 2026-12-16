"""Generic small-object feature learning. No external weights. PyTorch >=2.0."""
import torch
from torch import nn
import torch.nn.functional as F
from contextlib import contextmanager
from functools import wraps


def proj(c1,c2):
    return nn.Sequential(nn.Conv2d(c1,c2,1,bias=False),nn.BatchNorm2d(c2))


def directional_residual(z, tau=1., mode='adaptive'):
    """Symmetric prediction on shared projected features. FP32 stats, no wraparound.
    Affine null property holds at interior pixels; replicate boundary is not affine.
    Symmetric texture can defeat the reliability score; not an object probability.
    """
    if tau<=0: raise ValueError('tau must be positive')
    x=z.float(); h,w=x.shape[-2:]; pad=F.pad(x,(1,1,1,1),mode='replicate')
    pred=[]; variation=[]
    for dy,dx in ((0,1),(1,0),(1,1),(1,-1)):
        a=pad[...,1+dy:1+dy+h,1+dx:1+dx+w]; b=pad[...,1-dy:1-dy+h,1-dx:1-dx+w]
        pred.append((a+b)*.5); variation.append((a-b).abs().mean(1,keepdim=True))
    v=torch.stack(variation,1)
    if mode=='adaptive': weight=(-v/tau).softmax(1)
    elif mode=='uniform': weight=torch.full_like(v,.25)
    else: raise ValueError(mode)
    estimate=sum(weight[:,i]*p for i,p in enumerate(pred))
    return (x-estimate).to(z.dtype),weight

class CDPC(nn.Module):
    """Same-resolution residual supplement to an existing native ConvNormLayer."""
    def __init__(self, native, channels, width=16, tau=1., mode='adaptive'):
        super().__init__(); self.native=native; self.reduce=proj(channels,width); self.out=proj(width,channels)
        self.alpha=nn.Parameter(torch.tensor(.1)); self.tau=tau; self.mode=mode
    def forward(self,x):
        r,_=directional_residual(self.reduce(x),self.tau,self.mode)
        return self.native(x)+self.alpha*self.out(r)

class AuxSite(nn.Module):
    """Opt-in capture only during one loss call, never for plain predict/EMA."""
    def __init__(self):
        super().__init__(); self.capture=False; self.cache=None; self.epoch=0
    def clear(self): self.cache=None; self.capture=False
    def strip(self): self.clear()

class AuxTap(AuxSite):
    def __init__(self,c1,c2,geo=False,width=16):
        super().__init__(); assert c1==c2
        self.disc=nn.Conv2d(c1,1,1); self.geo_proj=proj(c1,width) if geo else None
        self.geo_head=nn.Conv2d(width,5,1) if geo else None
    def forward(self,x):
        if self.capture:
            self.cache={'disc':self.disc(x)}
            if self.geo_head is not None: self.cache['geo']=self.geo_head(self.geo_proj(x))
        return x
    def strip(self):
        super().strip(); self.disc=None; self.geo_head=None; self.geo_proj=None

class GeometryBridge(AuxSite):
    """P2->P3 carrier, no independent semantic backbone. Same projection used by geometry head."""
    def __init__(self,channels,c2=128,width=16,aux=False,mode='phase'):
        super().__init__(); cf,cc=channels; assert cc==c2
        self.fine=proj(cf,width); self.out=proj(width*4,c2); self.gamma=nn.Parameter(torch.tensor(.1)); self.mode=mode
        self.geo_head=nn.Conv2d(width,5,1) if aux else None
    def forward(self,x):
        fine,coarse=x; g=self.fine(fine)
        if self.capture and self.geo_head is not None: self.cache={'geo':self.geo_head(g)}
        h,w=coarse.shape[-2:]; dh,dw=2*h-g.shape[-2],2*w-g.shape[-1]
        if dh not in (0,1) or dw not in (0,1): raise ValueError('Expected adjacent pyramid levels')
        if dh or dw:g=F.pad(g,(0,dw,0,dh),mode='replicate')
        if self.mode=='phase': code=F.pixel_unshuffle(g,2)
        elif self.mode=='pool': code=F.avg_pool2d(g,2,2).repeat_interleave(4,1)
        else: raise ValueError(self.mode)
        return coarse+self.gamma*self.out(code)
    def strip(self): super().strip(); self.geo_head=None


def protected_add(q,s,eta):
    """Exact blockwise differences in real arithmetic, even 2:1 grid only."""
    if q.shape[-2:]!=tuple(2*v for v in s.shape[-2:]): raise ValueError('GPF requires exact 2:1 grid; use imgsz multiple of 32')
    return q+eta*F.interpolate(s,scale_factor=2,mode='nearest')


def assign_targets(logits,batch,ignore_cells=1):
    """Normalized augmented xywh labels. Positive center cell; collision smallest box wins.
    Ignore all cells intersecting any GT bbox expanded by ignore_cells. Never supervise ignored cells as negatives.
    Geometry labels are normalized cell offset and log width/height in cells.
    """
    b,_,h,w=logits.shape; device=logits.device
    boxes=batch['bboxes'].to(device=device,dtype=torch.float32).reshape(-1,4)
    indices=batch['batch_idx'].to(device=device,dtype=torch.long).reshape(-1)
    if boxes.shape[0]!=indices.numel(): raise ValueError('box/index length mismatch')
    if boxes.numel() and (not torch.isfinite(boxes).all() or (boxes[:,2:]<=0).any() or (boxes[:,:2]<0).any() or (boxes[:,:2]>1).any() or (indices<0).any() or (indices>=b).any()): raise ValueError('Invalid normalized xywh batch')
    positive=torch.zeros((b,h,w),device=device,dtype=torch.bool); ignored=positive.clone()
    target=torch.zeros((b,4,h,w),device=device,dtype=torch.float32)
    yy,xx=torch.meshgrid(torch.arange(h,device=device),torch.arange(w,device=device),indexing='ij')
    for i in range(b):
        a=boxes[indices==i]
        if not len(a):continue
        a=a*a.new_tensor([w,h,w,h]); cx=a[:,0].clamp(0,w-1e-4); cy=a[:,1].clamp(0,h-1e-4)
        ix=cx.long();iy=cy.long(); flat=iy*w+ix
        # Mark all expanded boxes; chunk to bound memory.
        for chunk in a.split(32):
            l,t=(chunk[:,:2]-chunk[:,2:]/2-ignore_cells).unbind(1); r,bt=(chunk[:,:2]+chunk[:,2:]/2+ignore_cells).unbind(1)
            mask=(xx[None]+1>l[:,None,None])&(xx[None]<r[:,None,None])&(yy[None]+1>t[:,None,None])&(yy[None]<bt[:,None,None])
            ignored[i]|=mask.any(0)
        # Stable ascending area, use first index among colliding centers.
        order=(a[:,2]*a[:,3]).argsort(stable=True); rank=torch.arange(len(a),device=device); chosen=torch.full((h*w,),len(a),device=device,dtype=torch.long)
        chosen.scatter_reduce_(0,flat[order],rank,reduce='amin',include_self=True)
        cells=torch.where(chosen<len(a))[0]; ids=order[chosen[cells]]; y=cells//w;x=cells%w
        positive[i,y,x]=True
        target[i,:,y,x]=torch.stack((cx[ids]-x,cy[ids]-y,a[ids,2].clamp_min(1e-4).log(),a[ids,3].clamp_min(1e-4).log()),0)
    return positive,~(ignored|positive),target


def disc_loss(logit,pos,neg,epoch=0,margin=1.,hard=True,rank=True):
    """Balanced positive and negative BCE; hard ranking from epoch 5, full at 15.
    A deterministic spread sample in warmup avoids score-driven random-init mining.
    No negative across ignored mask; no rank on empty image.
    """
    z=logit[:,0].float(); terms=[]; ranks=[]; ramp=min(1.,max(0.,(epoch-5)/10.))
    for i in range(len(z)):
        p=z[i][pos[i]]; n=z[i][neg[i]]; k=min(len(n),max(16,min(32,8*len(p))))
        if k:
            # Even deterministic spatial coverage for the easy-control branch.
            ids=torch.linspace(0,len(n)-1,k,device=n.device).long(); easy=n[ids]
            difficult=n[n.detach().topk(k).indices] if hard and ramp>0 else easy
            neg_term=(1-ramp)*F.softplus(easy).mean()+ramp*F.softplus(difficult).mean()
        else: neg_term=z[i].sum()*0; difficult=n
        positive=F.softplus(-p).mean() if len(p) else z[i].sum()*0
        terms.append(positive+neg_term)
        ranks.append(F.softplus(margin+difficult[None,:]-p[:,None]).mean()*ramp if rank and hard and len(p) and len(difficult) else z[i].sum()*0)
    return torch.stack(terms).mean(),torch.stack(ranks).mean()


def geo_loss(pred,pos,neg,target):
    # Center-cell balanced focal BCE, no fake Gaussian mask or segmentation claims.
    z=pred[:,0].float(); p=z[pos]; n=z[neg]
    heat=(F.softplus(-p)*torch.sigmoid(-p).square()).mean() if len(p) else z.sum()*0
    if len(n):heat=heat+(F.softplus(n)*torch.sigmoid(n).square()).mean()
    raw=pred[:,1:].float().permute(0,2,3,1)[pos]; t=target.permute(0,2,3,1)[pos]
    if not len(raw):return heat,raw.sum()*0,raw.sum()*0
    return heat,F.smooth_l1_loss(raw[:,:2].sigmoid(),t[:,:2]),F.smooth_l1_loss(raw[:,2:],t[:,2:])


def cdg_loss_wrapper(fn):
    @wraps(fn)
    def wrapped(self,batch,preds=None):
        cfg=self.yaml.get('cdg_aux')
        if not cfg or not self.training:return fn(self,batch,preds)
        if preds is not None:raise RuntimeError('CDG auxiliary loss requires fresh predictions inside loss()')
        sites=[m for m in self.modules() if isinstance(m,AuxSite)]
        if not sites: raise RuntimeError('cdg_aux enabled but no sites')
        for m in sites:m.clear();m.capture=True
        try:
            total,items=fn(self,batch,preds)
            ds=[];rs=[];gs=[]
            for m in sites:
                for kind,pred in (m.cache or {}).items():
                    pos,neg,t=assign_targets(pred,batch,int(cfg.get('ignore_cells',1)))
                    if kind=='disc':
                        d,r=disc_loss(pred,pos,neg,m.epoch,hard=cfg.get('hard',True),rank=cfg.get('rank',True)); ds.append(d);rs.append(r)
                    elif kind=='geo':
                        h,o,b=geo_loss(pred,pos,neg,t);gs.append(h+2*o+b)
            if len(ds)!=2 or len(gs)!=1:raise RuntimeError(f'Expected 2 discriminative and 1 geometry site; got {len(ds)},{len(gs)}')
            d=torch.stack(ds).mean();r=torch.stack(rs).mean();g=torch.stack(gs).mean()
            aux=cfg.get('disc_weight',.1)*(d+cfg.get('rank_weight',.25)*r)+cfg.get('geo_weight',.1)*g
            self.cdg_last_metrics={'disc':float(d.detach()),'rank':float(r.detach()),'geo':float(g.detach()),'aux':float(aux.detach())} if cfg.get('log_sync',False) else {'disc':d.detach(),'rank':r.detach(),'geo':g.detach(),'aux':aux.detach()}
            return total+aux,items # preserve host trainer's original 3-column contract
        finally:
            for m in sites:m.clear()
    return wrapped


def set_epoch(model,epoch):
    for m in model.modules():
        if isinstance(m,AuxSite):m.epoch=int(epoch)


def strip_aux(model):
    for m in list(model.modules()):
        if isinstance(m,AuxSite):m.strip()
    if hasattr(model,'yaml'):model.yaml.pop('cdg_aux',None)
    return model
