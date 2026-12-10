"""Explicit, idempotent minimal parser registration. No global monkey patch."""
import argparse, ast
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
TARGET=ROOT/'ultralytics/nn/tasks.py'
ANCHOR='elif m in (HRNetRepStarFast, BandRepStarFast):'
NEW='elif m in (HRNetRepStarFast, BandRepStarFast, HRNetDemandExp32):'
MARK='# >>> EXP32_DEMAND_FUSION >>>\nfrom ultralytics.nn.modules.exp32_demand import HRNetDemandExp32\n# <<< EXP32_DEMAND_FUSION <<<\n\n'
def patch(s,undo=False):
    if undo:
        if s.count(MARK)!=1 or s.count(NEW)!=1: raise RuntimeError('unexpected installed state')
        out=s.replace(MARK,'',1).replace(NEW,ANCHOR,1)
    elif MARK in s and NEW in s: return s
    else:
        if s.count(ANCHOR)!=1 or s.count('\ndef parse_model(')!=1 or MARK in s or NEW in s: raise RuntimeError('parser changed; audit manually; no file modified')
        out=s.replace('\ndef parse_model(', '\n'+MARK+'def parse_model(',1).replace(ANCHOR,NEW,1)
    ast.parse(out); return out
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--apply',action='store_true');p.add_argument('--uninstall',action='store_true');a=p.parse_args()
    s=TARGET.read_text(encoding='utf-8');out=patch(s,a.uninstall)
    print('No change' if out==s else f'{"Remove" if a.uninstall else "Register"} HRNetDemandExp32 in {TARGET}')
    if a.apply and out!=s:
        tmp=TARGET.with_suffix('.demand.tmp');tmp.write_text(out,encoding='utf-8');tmp.replace(TARGET)
    elif not a.apply: print('Dry-run; add --apply to write.')
