"""CPU tests of actual new operator code; no fake pass for full fork integration."""
import copy,unittest
import torch
from Exp32_Cooperative_Neck.ops import Broadcast,Complementary,Continuity,FineQuery,MemoryRead,EdgeNeck,JointRouter
from Exp32_Cooperative_Neck.plans import make_plan,validate_plan,coverage
from Exp32_Cooperative_Neck.install import transform
from Exp32_Cooperative_Neck.prepare_configs import make_cfg
from Exp32_Cooperative_Neck.specs import EXPS,PLAN_REQUIRED


def inputs():
    return [torch.randn(2,c,h,h,requires_grad=True) for c,h in zip((36,72,256),(16,8,4))]


def gradients(m,ys,aux=None):
    loss=sum(y.square().mean() for y in ys)+(aux if aux is not None else 0.)
    loss.backward()
    for name,p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.count_nonzero(),name


def plan():
    s3=[(t,i,j) for t in (1,3) for i in range(3) for j in range(3) if abs(i-j)==1]
    s4=[(1,i,j) for i in range(3) for j in range(3) if abs(i-j)==1]
    return make_plan(s3,s4,'TEST',explicit=[(0,2),(1,0)])


class TestOps(unittest.TestCase):
    def setUp(self):torch.manual_seed(0)
    def test_nr2(self):
        m=Broadcast();x=inputs();ys=m(x,x[2]*.3);gradients(m,ys)
        self.assertEqual([y.shape for y in ys],[z.shape for z in x])
    def test_nr3(self):
        for aux in (.02,0.):
            m=Complementary(aux_weight=aux);ys,a=m(inputs());gradients(m,ys,a)
            self.assertEqual(a is None,aux==0.)
    def test_nl1_nl3(self):
        for e in ([(0,2)],[(0,2),(1,0)],[(2,0)]):
            m=EdgeNeck(e);gradients(m,m(inputs()))
    def test_nl2(self):
        m=EdgeNeck([(i,j) for i in range(3) for j in range(3) if i!=j]);r=JointRouter([1,2,3,4,2,1],[.1,.3,.2,.1,0,-.1],.6)
        x=inputs();mask=r();ys=m(x,mask);self.assertLessEqual(float((r.hard()*r.costs).sum()),r.cap)
        (sum(y.square().mean() for y in ys)+r.cost_loss()).backward();self.assertTrue(r.logits.grad.count_nonzero())
        m.eval();r.eval()
        with torch.no_grad():
            y=m(x,r());f=copy.deepcopy(m);f.prune(r.hard().bool().tolist());z=f(x)
            for a,b in zip(y,z):torch.testing.assert_close(a,b,rtol=0,atol=0)
            self.assertLess(len(f.maps),len(m.maps))
    def test_nd1(self):
        for use in (True,False):
            m=Continuity(use_prior=use);hist=[torch.randn(2,3,8,8).softmax(1).requires_grad_() for _ in range(3)]
            ys=m(inputs(),hist if use else None);gradients(m,ys)
            # Prior conv starts zero; after a gradient step history itself can influence output.
            if use:
                with torch.no_grad():
                    for p in m.parameters():p.sub_(.1*p.grad)
                x=inputs();a=m(x,hist);b=m(x,[h.flip(1) for h in hist]);self.assertTrue(any(not torch.equal(v,w) for v,w in zip(a,b)))
    def test_nd2_nd3(self):
        for contrast in (True,False):
            m=FineQuery(contrast=contrast);x=inputs();y=m(x);self.assertEqual(y.shape,x[0].shape);gradients(m,[y])
    def test_nc(self):
        for mode in ('fresh','reuse','delta'):
            m=MemoryRead(mode);x=inputs();raw=[x[0],x[1],torch.randn(2,144,4,4,requires_grad=True)]
            state={'memory':[torch.randn(2,16,8,8,requires_grad=True) for _ in range(3)],'oracle':[torch.randn(2,16,8,8) for _ in range(3)]}
            ys,a=m(raw,x,x[2]*.3,state);gradients(m,ys,a)
            self.assertEqual(a is not None,mode=='fresh');m.eval()
            with torch.no_grad():
                state.pop('oracle');aa,_=m(raw,x,x[2]*.3,state);m(raw,[t*2 for t in x],x[2],state);bb,_=m(raw,x,x[2]*.3,state)
                for v,w in zip(aa,bb):torch.testing.assert_close(v,w,rtol=0,atol=0)
    def test_plan(self):
        p=plan();self.assertEqual(len(p['stage3']),8);self.assertEqual(len(p['stage4']),4)
        bad=copy.deepcopy(p);bad['stage3'][0]=[0,0,2]
        with self.assertRaises(ValueError):validate_plan(bad)
        self.assertEqual(coverage([(0,1,0),(0,2,1)],1),[{0},{0,1},{1,2}])
        scores={'split':'val','source_weights_sha256':'TEST','edges':[{'edge':[i,j],'delta_ap_pp':1. if (i,j)==(0,2) else -1.,'delta_latency_ms':.1} for i in range(3) for j in range(3) if i!=j]}
        self.assertEqual(make_plan(p['stage3'],p['stage4'],'TEST',scores)['neck_edges'],[[0,2]])
    def test_parser_patch(self):
        original='\ndef parse_model(d, ch, verbose=True, warehouse_manager=None):\n    if False: pass\n    elif m in (HRNetRepStarFast, BandRepStarFast, HRNetDemandExp32):\n        pass\n'
        a=transform(original);self.assertEqual(a,transform(a));self.assertEqual(transform(a,True),original)
    def test_configs(self):
        base={'nc':80,'scales':{'l':[1.,1.,1024]},'backbone':[[-1,1,'HRNetRepStarFast',[True]],*[ [0,1,'HRNetFeature',[i]] for i in range(3)]],'head':[[[15,18,21],1,'RTDETRDecoder',['nc',256,300,4,8,3]]]}
        for e in EXPS:
            d=make_cfg(base,e,plan() if e in PLAN_REQUIRED else None)
            self.assertEqual(d['head'][-1][3],base['head'][-1][3]);self.assertEqual(d['backbone'][1:],base['backbone'][1:])
            if e!='LF0':self.assertEqual(d['head'][0][0],[1,2,3]);self.assertEqual(d['backbone'][0][3][1],e)

if __name__=='__main__':
    torch.set_num_threads(1);unittest.main(verbosity=2)
