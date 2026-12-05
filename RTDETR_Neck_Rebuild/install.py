"""Install an opt-in parser branch, with dry-run and reversible sentinel edits."""
from pathlib import Path
import argparse, ast, re, subprocess

BEGIN='# >>> NECK_REBUILD_BEGIN >>>'; END='# <<< NECK_REBUILD_END <<<'
IMPORT=f'''{BEGIN}
from RTDETR_Neck_Rebuild.modules import (NRFeature, NativePreservingFusion, ConflictAwarePAN,
    PredictiveResidualFusion, NativeMessagePyramid, LatentContextPyramid,
    DetailSemanticPyramid, LiftingPyramid)
{END}
'''
BRANCH=f'''        {BEGIN}
        elif m in (NativePreservingFusion, PredictiveResidualFusion):
            assert isinstance(f, list) and len(f) == 2 and n == 1
            c2 = int(args[0])
            args = [[ch[x] for x in f], *args]
        elif m is ConflictAwarePAN:
            assert isinstance(f, int) and n == 1
            c2 = (ch[f], ch[f])
        elif m in (NativeMessagePyramid, LatentContextPyramid, DetailSemanticPyramid, LiftingPyramid):
            assert isinstance(f, list) and len(f) == 3 and n == 1
            c2 = (int(args[0]),) * 3
            args = [[ch[x] for x in f], *args]
        elif m is NRFeature:
            c2 = ch[f][int(args[0])]
        {END}
'''

def strip(s):
    return re.sub(r'(?m)^[ \t]*'+re.escape(BEGIN)+r'\n[\s\S]*?^[ \t]*'+re.escape(END)+r'\n','',s)

def patch(s):
    if IMPORT in s and BRANCH in s:
        ast.parse(s)
        return s
    s=strip(s)
    anchor='def parse_model('
    branch='        elif m in (RTDETRDecoder, UAVResearchDecoder, TinyUAVDecoder):'
    if s.count(anchor)!=1 or s.count(branch)!=1:
        raise RuntimeError('Parser anchor changed; inspect tasks.py manually. No write.')
    s=s.replace(anchor,IMPORT+'\n'+anchor,1).replace(branch,BRANCH+branch,1)
    ast.parse(s); return s

def main():
    p=argparse.ArgumentParser(); p.add_argument('--repo',default=str(Path(__file__).resolve().parents[1])); p.add_argument('--apply',action='store_true'); p.add_argument('--uninstall',action='store_true'); a=p.parse_args()
    root=Path(a.repo).resolve(); target=root/'ultralytics/nn/tasks.py'
    if not (root/'RTDETR_Neck_Rebuild/modules.py').is_file(): raise SystemExit('Extract suite directly under repository root first.')
    old=target.read_text(encoding='utf-8'); new=strip(old) if a.uninstall else patch(old); ast.parse(new)
    if a.apply:
        target.write_text(new,encoding='utf-8'); print('Parser updated' if new!=old else 'Already configured')
    else: print('Dry run OK. Add --apply to write parser changes.')
if __name__=='__main__': main()
