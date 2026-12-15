"""Generate from audited 27-layer R18 topology, with exact baseline control."""
import argparse,copy,json
from pathlib import Path
import yaml
MATRIX=[('E0_R18',0,0,0,0),('E1_Aux',0,0,0,1),('E2_CDPC_Aux',1,0,0,1),('E3_GPT_Aux',0,1,0,1),('E4_GPF_Aux',0,0,1,1),('E5_Backbone_Aux',1,1,0,1),('E6_Structure',1,1,1,0),('E7_CDG_DETR',1,1,1,1)]
EXTRA=[('C0_CDPC_Uniform',1,0,0,1,{'direction':'uniform'}),('C1_GPT_Pool',0,1,0,1,{'phase':'pool'}),('C2_GPF_Bilinear',0,0,1,1,{'fusion':'bilinear'}),('C3_Aux_Easy',0,0,0,1,{'hard':False}),('C4_Aux_NoRank',0,0,0,1,{'rank':False})]
EXPECTED=['ConvNormLayer']*3+['nn.MaxPool2d']+['Blocks']*4+['Conv','AIFI','Conv','nn.Upsample','Conv','Concat','RepC3','Conv','nn.Upsample','Conv','Concat','RepC3','Conv','Concat','RepC3','Conv','Concat','RepC3','RTDETRDecoder']
def generate(base,c,g,n,a,options=None):
    opt=options or {}; old=base['backbone']+base['head'];out=copy.deepcopy(base)
    if [v[2] for v in old]!=EXPECTED or [v[3][0] for v in old[4:8]]!=[64,128,256,512]:raise ValueError('Unexpected native R18 layout')
    if not(c or g or n or a):return out
    layers=[]; idx={}
    def emit(f,k,m,args):layers.append([f,k,m,args]);return len(layers)-1
    def remap(f,i):
        def one(j):
            if i==0 and j==-1:return -1
            return idx[i+j if j<0 else j]
        return [one(j) for j in f] if isinstance(f,list) else one(f)
    for i,(f,k,m,args) in enumerate(old):
        if n and i in (16,18):continue
        if n and i==19:
            idx[i]=emit([idx[15],idx[17]],1,'CDGProtectedFuse',[256,64,3,opt.get('fusion','protected')]);continue
        args=copy.deepcopy(args);fr=remap(f,i)
        if c and i in (4,5):m='CDGStage';args=[args[0],args[2],args[3],args[4],16,opt.get('direction','adaptive')]
        idx[i]=emit(fr,k,m,args)
        if i==4 and a:idx[i]=emit(idx[i],1,'AuxTap',[64,not bool(g),16])
        if i==5:
            if g:idx[i]=emit([idx[4],idx[5]],1,'GeometryBridge',[128,16,bool(a),opt.get('phase','phase')])
            if a:idx[i]=emit(idx[i],1,'AuxTap',[128,False,16])
        if i==7:boundary=len(layers)
    out['backbone']=layers[:boundary];out['head']=layers[boundary:]
    if a:out['cdg_aux']={'disc_weight':.1,'rank_weight':.25,'geo_weight':.1,'ignore_cells':1,'hard':opt.get('hard',True),'rank':opt.get('rank',True)}
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--base',required=True);p.add_argument('--out',required=True);a=p.parse_args();base=yaml.safe_load(Path(a.base).read_text());dst=Path(a.out);dst.mkdir(parents=True,exist_ok=True)
    for name,c,g,n,s,*options in MATRIX+EXTRA:
        (dst/(name+'.yaml')).write_text(yaml.safe_dump(generate(base,c,g,n,s,options[0] if options else None),sort_keys=False))
    print('Generated',len(MATRIX)+len(EXTRA),'configs')
if __name__=='__main__':main()
