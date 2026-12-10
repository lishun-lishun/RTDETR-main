import copy
import torch
from ultralytics.nn.tasks import RTDETRDetectionModel, yaml_model_load
from ultralytics.models.rtdetr.train import RTDETRTrainer
from .ops import ExchangeStage

class DemandDetectionModel(RTDETRDetectionModel):
    def loss(self,batch,preds=None):
        loss,items=super().loss(batch,preds)
        if self.training:
            costs=[m.routing_cost() for m in self.model.modules() if isinstance(m,ExchangeStage)]
            costs=[c for c in costs if c is not None]
            if costs: loss=loss+torch.stack(costs).mean()
        return loss,items

def build_paired(cfg,nc=1,verbose=True):
    d=copy.deepcopy(cfg) if isinstance(cfg,dict) else yaml_model_load(str(cfg))
    if d['backbone'][0][2]=='HRNetRepStarFast':
        return RTDETRDetectionModel(d,nc=nc,verbose=verbose)
    base=copy.deepcopy(d);base['backbone'][0]=[-1,1,'HRNetRepStarFast',[d['backbone'][0][3][0]]]
    # Same RNG stream for all shared detector tensors, regardless of custom parameter count.
    with torch.random.fork_rng(devices=[]):
        m=DemandDetectionModel(d,nc=nc,verbose=verbose)
    ref=RTDETRDetectionModel(base,nc=nc,verbose=False)
    src=ref.state_dict();dst=m.state_dict();shared={}
    for k,v in dst.items():
        alt=k.replace('.stage3.units.','.stage3.').replace('.stage4.units.','.stage4.')
        if alt in src and v.shape==src[alt].shape: shared[k]=src[alt]
        elif k in src and v.shape==src[k].shape: shared[k]=src[k]
    # Every unchanged branch/neck tensor must actually be copied.
    missing=[k for k in dst if k not in shared and not any(s in k for s in ('.bank.','.logits','.edge_cost'))]
    if missing: raise RuntimeError(f'Unexpected unmatched tensors: {missing[:20]}')
    m.load_state_dict(shared,strict=False)
    print(f'Paired init: {len(shared)}/{len(dst)} tensors copied; only new bank/router tensors remain.')
    return m

class DemandTrainer(RTDETRTrainer):
    def get_model(self,cfg=None,weights=None,verbose=True):
        if weights is not None:
            raise RuntimeError('This suite only supports fresh paired training; resume requires audited extension.')
        return build_paired(cfg,nc=self.data['nc'],verbose=verbose)
