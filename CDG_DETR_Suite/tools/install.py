"""Fail-closed, opt-in source patch; dry run by default; no Git mutation."""
import argparse,ast,shutil
from pathlib import Path
HERE=Path(__file__).resolve().parents[1]
def patch(s):
    if 'CDG_SUITE_BEGIN' in s:return s
    tree=ast.parse(s); classes=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='RTDETRDetectionModel']
    if len(classes)!=1:raise ValueError('RTDETRDetectionModel class not found')
    cls=classes[0];loss=[n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='loss']
    if len(loss)!=1 or loss[0].decorator_list:raise ValueError('Unexpected loss method; manual review')
    if [a.arg for a in loss[0].args.args]!=['self','batch','preds']:raise ValueError('Unexpected loss signature')
    lines=s.splitlines(keepends=True)
    lines.insert(loss[0].lineno-1,'    @cdg_loss_wrapper\n')
    lines.insert(cls.lineno-1,'# >>> CDG_SUITE_BEGIN >>>\nfrom ultralytics.nn.modules.cdg_host import CDGStage, CDGProtectedFuse, GeometryBridge, AuxTap, cdg_loss_wrapper\n# <<< CDG_SUITE_END <<<\n\n')
    s=''.join(lines)
    mark='        # >>> [NECK_V2_BEGIN] >>>'
    if s.count(mark)!=1:raise ValueError('Parser anchor mismatch; manual review')
    block='''        # >>> [CDG_SUITE_PARSER] >>>
        elif m in (CDGStage, AuxTap):
            c1, c2 = ch[f], args[0]
            args = [c1, c2, *args[1:]]
        elif m in (GeometryBridge, CDGProtectedFuse):
            c2 = args[0]
            args = [[ch[x] for x in f], c2, *args[1:]]
        # <<< [CDG_SUITE_PARSER] <<<
'''
    s=s.replace(mark,block+mark,1);compile(s,'tasks.py','exec');return s

def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',default=str(HERE.parent));p.add_argument('--apply',action='store_true');a=p.parse_args();root=Path(a.repo).resolve();tasks=root/'ultralytics/nn/tasks.py';dest=tasks.parent/'modules';s=tasks.read_text(encoding='utf-8');new=patch(s)
    sources=[HERE/'modules'/f for f in ('cdg_core.py','cdg_host.py')]
    for f in sources:
        target=dest/f.name
        if target.exists() and target.read_bytes()!=f.read_bytes():raise SystemExit(f'Refusing to overwrite different {target}')
    if a.apply:
        if new!=s:
            backup=tasks.with_name('tasks.py.cdg_backup')
            if backup.exists():raise SystemExit('Backup exists; inspect manually')
            shutil.copy2(tasks,backup)
        for f in sources:shutil.copy2(f,dest/f.name)
        if new!=s:tasks.write_text(new,encoding='utf-8')
        print('CDG installed; inspect git diff and run smoke test.')
    else:print('Dry-run passed; use --apply after review.')
if __name__=='__main__':main()
