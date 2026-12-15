"""Adapter for audited repository BasicBlock/Blocks/RepC3 interfaces."""
from torch import nn
import torch
import torch.nn.functional as F
from .block import Blocks,BasicBlock,RepC3
from .cdg_core import CDPC,GeometryBridge,AuxTap,proj,protected_add,cdg_loss_wrapper

class CDGStage(nn.Module):
    def __init__(self,c1,c2,count,stage,act='relu',width=16,mode='adaptive'):
        super().__init__()
        self.stage=Blocks(c1,c2,BasicBlock,count,stage,act=act)
        # Modify only branch2b of last same-resolution residual block, preserve its BN/activation.
        last=self.stage.blocks[-1]
        if count<2 or not last.shortcut:raise ValueError('Expected native stride-1 residual block')
        last.branch2b=CDPC(last.branch2b,c2,width,mode=mode)
    def forward(self,x):return self.stage(x)

class CDGProtectedFuse(nn.Module):
    """Input [coarse lateral, fine native projection]. Only P3 top-down node changed.
    Protected 64 channels get no spatial conv/activation after addition.
    Native decoder input projection may mix channels; guarantee is local to this node.
    """
    def __init__(self,channels,c2=256,geo=64,n=3,mode='protected'):
        super().__init__(); cc,cf=channels
        self.fine=proj(cf,geo);self.coarse=proj(cc,geo);self.eta=nn.Parameter(torch.tensor(.1));self.mode=mode
        self.semantic=RepC3(cc+cf,c2-geo,n,e=.5)
    def forward(self,x):
        c,f=x; q=self.fine(f); s=self.coarse(c)
        if self.mode=='protected':g=protected_add(q,s,self.eta)
        elif self.mode=='bilinear':g=q+self.eta*F.interpolate(s,size=q.shape[-2:],mode='bilinear',align_corners=False)
        else:raise ValueError(self.mode)
        return torch.cat((g,self.semantic(torch.cat((F.interpolate(c,size=f.shape[-2:],mode='nearest'),f),1))),1)
