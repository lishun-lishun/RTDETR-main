"""Generate separate, hash-checked configurations. Never overwrite a differing file."""
import argparse, copy, hashlib, json, os, tempfile
from pathlib import Path
import yaml
from .specs import SPECS, NECKS
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write_once(path,text):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists() and path.read_text(encoding='utf-8')!=text:
        raise RuntimeError(f'Refusing to overwrite different file: {path}; use new version directory')
    if not path.exists():
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            tmp.write(text.encode('utf-8'))
        try:
            try:
                os.link(tmp.name, path)
            except FileExistsError:
                if path.read_text(encoding='utf-8') != text:
                    raise RuntimeError(f'Concurrent config mismatch: {path}')
        finally:
            Path(tmp.name).unlink()

def build(neck, snapshot=False):
    src=ROOT/NECKS[neck] if not snapshot else HERE/'snapshots'/f'{neck}.yaml'
    base=yaml.safe_load(src.read_text(encoding='utf-8'))
    assert set(base)<= {'nc','scales','backbone','head'},'Unexpected optional loss/architecture config'
    assert len(base['backbone'])==4 and base['head'][-1][:3]==[[15,18,21],1,'RTDETRDecoder']
    assert [x[2] for x in base['backbone'][1:]]==['HRNetFeature']*3
    assert [x[3] for x in base['head'] if x[2]=='AIFI']==[[1024 if neck=='paper_native' else 512,8]]
    assert [x[1] for x in base['head'] if x[2]=='RepC3']==[3 if neck=='paper_native' else 2]*4
    base['backbone'][0]=[-1,1,'HRNetRepStarFast',[True]]
    out=HERE/'configs'/neck;manifest={'neck':neck,'loss':'native_giou','source':NECKS[neck],'source_sha256':sha(src),'experiments':{}}
    for k,(name,s3,s4) in SPECS.items():
        d=copy.deepcopy(base)
        if k!='R0': d['backbone'][0]=[-1,1,'HRNetDemandExp32',[True,k]]
        path=out/f'{k}.yaml';write_once(path,yaml.safe_dump(d,sort_keys=False))
        manifest['experiments'][k]={'name':name,'stage3':s3,'stage4':s4,'sha256':sha(path)}
    # Snapshot manifests are NOT accepted for actual training; source hash must match live source.
    write_once(out/'manifest.json',json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
    print(f'{neck}: {len(SPECS)} configs, {out}')
    return manifest

def load_config(neck,exp):
    folder=HERE/'configs'/neck
    path=folder/f'{exp}.yaml'
    if not (folder/'manifest.json').exists(): build(neck)
    manifest=json.loads((folder/'manifest.json').read_text())
    if sha(ROOT/NECKS[neck])!=manifest['source_sha256'] or sha(path)!=manifest['experiments'][exp]['sha256']:
        raise RuntimeError('Config or source changed. Regenerate in a new experiment version after audit.')
    return path

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--neck',choices=[*NECKS,'both'],default='both');p.add_argument('--snapshot',action='store_true',help='offline static generation only');a=p.parse_args()
    for n in NECKS if a.neck=='both' else [a.neck]: build(n,a.snapshot)
