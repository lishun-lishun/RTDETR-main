"""Audit known source and add only one parser import/tuple entry. Dry-run by default."""
import argparse,ast,hashlib,os,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
EXPECTED={
 'Exp32_Demand_Fusion/ops.py':'f70fb59b23303c0b63bf1e301d1b48d68ea546f1',
 'Exp32_Demand_Fusion/specs.py':'31d151b43e06cc151236c4bbb9fde592e1044a3d',
 'Exp32_Demand_Fusion/trainer.py':'3241f4ddd6c7cd0f37bb7bbbdd6b1ce88d19c956',
 'ultralytics/nn/modules/exp32_demand.py':'dff4205d951dc6c87b67f4345cbf04fef89b210e',
 'ultralytics/nn/modules/hrnet_lite_suite.py':'f4170050c8cf8a115054290efc5447b0b588d2ec',
 'RTDETR_Exp31_32_Ablation/configs/04_imp1_exp32_hrnetrepstarfast.yaml':'3c8c0e1b2871bf4c562e2f473308a2d3ef636548',
}
ANCHOR='elif m in (HRNetRepStarFast, BandRepStarFast, HRNetDemandExp32):'
EXTENDED='elif m in (HRNetRepStarFast, BandRepStarFast, HRNetDemandExp32, CooperativeBackboneNeck, FrozenL2Backbone):'
IMPORT='\n# >>> EXP32_COOPERATIVE_NECK >>>\nfrom Exp32_Cooperative_Neck.model import CooperativeBackboneNeck, FrozenL2Backbone\n# <<< EXP32_COOPERATIVE_NECK <<<\n'


def blob(path):
    b=Path(path).read_bytes();return hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()


def audit(root=ROOT):
    errors=[f'{p}: expected {s}, got {blob(root/p) if (root/p).is_file() else "missing"}' for p,s in EXPECTED.items() if not (root/p).is_file() or blob(root/p)!=s]
    if errors:raise RuntimeError('Source differs from audited 505e8b7; review and update code before training:\n'+'\n'.join(errors))


def transform(s,remove=False):
    if remove:
        if IMPORT not in s and EXTENDED not in s:return s
        if s.count(IMPORT)!=1 or s.count(EXTENDED)!=1:raise RuntimeError('Partial/conflicting registration')
        out=s.replace(IMPORT,'',1).replace(EXTENDED,ANCHOR,1)
    elif IMPORT in s or EXTENDED in s:
        if s.count(IMPORT)!=1 or s.count(EXTENDED)!=1:raise RuntimeError('Partial/conflicting registration')
        return s
    else:
        anchor='\ndef parse_model(d, ch, verbose=True, warehouse_manager=None):'
        if s.count(anchor)!=1 or s.count(ANCHOR)!=1:raise RuntimeError('Unexpected parser anchors; audit actual parser')
        out=s.replace(anchor,IMPORT+anchor,1).replace(ANCHOR,EXTENDED,1)
    ast.parse(out);return out


def main():
    p=argparse.ArgumentParser();p.add_argument('--apply',action='store_true');p.add_argument('--uninstall',action='store_true');a=p.parse_args()
    if not a.uninstall:audit()
    path=ROOT/'ultralytics/nn/tasks.py';old=path.read_text(encoding='utf-8');new=transform(old,a.uninstall)
    if new==old:print('No change; registration already in requested state');return
    if not a.apply:print('Dry-run: only tasks.py parser registration would change; add --apply');return
    backup=path.with_suffix('.py.before_cooperative_neck')
    if not a.uninstall and not backup.exists():backup.write_bytes(path.read_bytes())
    with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=path.parent,delete=False) as f:f.write(new);tmp=f.name
    os.chmod(tmp,path.stat().st_mode & 0o777);os.replace(tmp,path)
    print('Updated',path,'backup',backup)
if __name__=='__main__':main()
