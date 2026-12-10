"""CPU standalone tests with a fixture matching the fork's HR module interface.
NOT a test of actual Ultralytics parser/decoder or CUDA.
"""
import copy,io
import torch
from torch import nn
from Exp32_Demand_Fusion.ops import ExchangeStage,FeatureBank,native_features,native_fuse
from Exp32_Demand_Fusion.specs import SPECS
from Exp32_Demand_Fusion.install import patch

class FixtureUnit(nn.Module):
    def __init__(self,ch):
        super().__init__();self.branches=nn.ModuleList(nn.Sequential(nn.Conv2d(c,c,3,padding=1),nn.ReLU()) for c in ch)
        self.fuse_layers=nn.ModuleList(nn.ModuleList(None if abs(i-j)!=1 else nn.Conv2d(ch[j],ch[i],1 if j>i else 3,1 if j>i else 2,0 if j>i else 1) for j in range(3)) for i in range(3))
    def forward(self,x):return native_fuse(self,native_features(self,x))
    def switch_to_deploy(self):pass

def features(ch):return [torch.randn(2,c,16//(2**i),16//(2**i)) for i,c in enumerate(ch)]
def compare(a,b):
    for x,y in zip(a,b):torch.testing.assert_close(x,y,atol=1e-6,rtol=1e-5)

def test_all_variants():
    for k,(_,s3,s4) in SPECS.items():
        for n,ch,hw,spec in [(4,(18,36,72),(160,80,40),s3),(2,(36,72,144),(80,40,20),s4)]:
            if spec is None:continue
            torch.manual_seed(0)
            u=ExchangeStage([FixtureUnit(ch) for _ in range(n)],ch,hw,**spec)
            x=features(ch);y=u(x);assert [z.shape for z in y]==[z.shape for z in x]
            loss=sum(z.square().mean() for z in y)
            c=u.routing_cost();loss=loss if c is None else loss+c
            loss.backward();assert torch.isfinite(loss)
            for name,p in u.named_parameters():
                if 'bank.' in name or name=='logits':assert p.grad is not None and p.grad.abs().sum()>0,(k,name)
            # New tensors are leaf params; no forward graph cached on modules.
            u.eval();other=features(ch)
            with torch.no_grad():
                a=u(x);u(other);compare(a,u(x))
                trace=[];compare(a,u(x,diagnostics=trace))
                if spec["kind"] in ("full","hold","delta"): assert len(trace)==n and all("relative_bank_l2" in item for item in trace)
                v=copy.deepcopy(u);compare(a,v(x))
                if spec['kind']=='route':
                    old=sum(p.numel() for p in v.parameters());before=v.route_report();v.prune_routes();after=v.route_report()
                    assert len(after['selected'])==spec['budget'] and before['selected']==after['selected']
                    assert sum(op is not None for unit in v.units for row in unit.fuse_layers for op in row)==spec['budget']
                    assert sum(p.numel() for p in v.parameters())<old
                    assert not hasattr(v,'logits');compare(a,v(x));v.switch_to_deploy();v.switch_to_deploy();compare(a,v(x))
                    buf=io.BytesIO();torch.save(v,buf);buf.seek(0);compare(a,torch.load(buf,weights_only=False)(x))
            print('PASS',k,'stage',n)

def test_fixed_equivalence():
    ch=(18,36,72);orig=nn.Sequential(*[FixtureUnit(ch) for _ in range(4)]).eval();fixed=ExchangeStage(copy.deepcopy(orig),ch,(160,80,40),'fixed',schedule=(0,1,2,3)).eval()
    x=features(ch);compare(orig(x),fixed(x))

def test_delta_exact_full_rank():
    ch=(18,36,72);bank=FeatureBank(ch,width=16,mode='mean',rank=16).double()
    a=bank.aligned([x.double() for x in features(ch)]);b=bank.aligned([x.double() for x in features(ch)])
    for e,d in zip(bank.encode(b),bank.update(bank.encode(a),b,a)):
        torch.testing.assert_close(e,d,atol=3e-6,rtol=3e-6) # SVD init used float32

def test_patch():
    s='def f(m):\n    if m is None: pass\n    elif m in (HRNetRepStarFast, BandRepStarFast): pass\n\ndef parse_model(d,ch): pass\n'
    p=patch(s);assert patch(p)==p;assert patch(p,True)==s

if __name__=='__main__':
    torch.set_num_threads(1)
    test_fixed_equivalence();test_delta_exact_full_rank();test_patch();test_all_variants();print('ALL STANDALONE TESTS PASSED')
