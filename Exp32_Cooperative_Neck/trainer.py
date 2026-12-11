"""Paired initialization against the existing Demand_Fusion native model.
Auxiliary tensors captured only during the synchronous loss call; hook always removed.
"""
import copy
import torch
from ultralytics.nn.tasks import RTDETRDetectionModel,yaml_model_load
from ultralytics.models.rtdetr.train import RTDETRTrainer
from Exp32_Demand_Fusion.trainer import build_paired as native_paired
from Exp32_Demand_Fusion.ops import ExchangeStage
from .model import CooperativeBackboneNeck,FrozenL2Backbone
from .prepare_configs import source_cfg


class CooperativeDetector(RTDETRDetectionModel):
    def loss(self,batch,preds=None):
        m=self.model[0];captured=[];handle=None
        if self.training and isinstance(m,CooperativeBackboneNeck):
            if preds is not None and m.exp in ('NR3','NC1'):raise RuntimeError('Auxiliary loss requires fresh forward')
            if preds is None:handle=m.neck.register_forward_hook(lambda module,args,result:captured.append(result[1]))
        try:loss,items=super().loss(batch,preds)
        finally:
            if handle is not None:handle.remove()
        if self.training:
            parts={}
            aux=[a for a in captured if a is not None]
            if aux:parts['neck_aux']=torch.stack(aux).mean()
            if isinstance(m,CooperativeBackboneNeck) and hasattr(m,'joint'):parts['joint_cost']=m.joint.cost_loss()
            else:
                costs=[s.routing_cost() for s in m.modules() if isinstance(s,ExchangeStage)]
                costs=[x for x in costs if x is not None]
                if costs:parts['lsr_cost']=torch.stack(costs).mean()
            for a in parts.values():loss=loss+a
            # Only detached scalar telemetry; no autograd graph or activation retained.
            self.aux_latest={k:v.detach() for k,v in parts.items()}
        return loss,items


def copy_subset(dst,src):
    d=dst.state_dict();s=src.state_dict()
    mismatch=[k for k,v in d.items() if k not in s or s[k].shape!=v.shape]
    if mismatch:raise RuntimeError(f'Unexpected unmatched unchanged backbone tensors: {mismatch[:15]}')
    dst.load_state_dict({k:s[k] for k in d},strict=True)


def build_paired(cfg,nc=1,verbose=True):
    d=copy.deepcopy(cfg) if isinstance(cfg,dict) else yaml_model_load(str(cfg))
    entry=d['backbone'][0];pretrained=entry[3][0]
    # The new network is initialized in a CPU RNG fork; native paired model gets the reference RNG stream.
    with torch.random.fork_rng(devices=[]):m=CooperativeDetector(d,nc=nc,verbose=verbose)
    bb=m.model[0];variant=bb.variant
    base=source_cfg();base['backbone'][0]=[-1,1,'HRNetRepStarFast',[pretrained]] if variant=='R0' else [-1,1,'HRNetDemandExp32',[pretrained,variant]]
    ref=native_paired(base,nc=nc,verbose=False)
    if isinstance(bb,FrozenL2Backbone):
        copy_subset(bb,ref.model[0])
        # All existing head layers identical.
        for dst,src in zip(m.model[1:],ref.model[1:]):dst.load_state_dict(src.state_dict(),strict=True)
    else:
        copy_subset(bb.bb,ref.model[0])
        for i,idx in enumerate((13,8,4)):
            if not isinstance(bb.neck.proj[i],torch.nn.Identity):bb.neck.proj[i].load_state_dict(ref.model[idx].state_dict(),strict=True)
        bb.neck.aifi.load_state_dict(ref.model[5].state_dict(),strict=True)
        m.model[-1].load_state_dict(ref.model[-1].state_dict(),strict=True)
    print('Paired native branch / AIFI / lateral projection / Decoder tensors copied exactly; new operators initialized independently.')
    return m


class CooperativeTrainer(RTDETRTrainer):
    def get_model(self,cfg=None,weights=None,verbose=True):
        if weights is not None:raise RuntimeError('Fresh paired experiments only; resume and warm-start require separate audited protocol')
        return build_paired(cfg,nc=self.data['nc'],verbose=verbose)
