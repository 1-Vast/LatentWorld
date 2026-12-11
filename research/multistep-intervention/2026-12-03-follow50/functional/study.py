from pathlib import Path
from itertools import combinations
from collections import defaultdict
import hashlib,json,sys
import numpy as np
OLD=Path('/root/autodl-tmp/lcw_functional_branch30_20261203')
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(OLD))
from panel import load
from sheets import rows
def dump(name,obj):
    (ROOT/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False))
def prepare():
    names,genes,actions,x,p,m,oldgroups,meta=load(OLD)
    n=len(actions);names=list(names)+['II-18']
    assert len(names)==7
    blocks=defaultdict(lambda:defaultdict(list))
    aux=defaultdict(list)
    for r in list(rows(OLD/'raw/dtp2.xlsx'))[2:]:
        if len(r)<9 or r[0] not in names or (str(r[1]).strip(),r[2]) not in actions:continue
        g=names.index(r[0]);a=actions.index((r[1].strip(),r[2]));mode=str(r[4]).lower()
        if not all(isinstance(r[i],(float,int)) and np.isfinite(r[i]) for i in (5,6,7)) or r[5]<=0 or r[7]<=0:continue
        if mode=='sequential':blocks[g,r[5],r[7]][a].append(1-r[6]/r[5])
        elif mode=='upfront':aux[g,a,0].append(1-r[6]/r[5])
        if isinstance(r[8],(int,float)):aux[g,a,1].append(1-r[8]/r[7])
    groups=[];sums=defaultdict(list)
    for (g,c1,c2),data in sorted(blocks.items()):
        aa=np.array(sorted(data)); yy=np.array([np.median(data[a]) for a in aa])
        for a,y in zip(aa,yy):sums[g,a].append(y)
        groups.append(dict(g=g,a=aa.tolist(),y=yy.tolist(),reference=[c1,c2]))
    seq=np.array([[np.median(sums[g,a]) for a in range(n)] for g in range(7)])
    aux=np.array([[[np.median(aux[g,a,i]) if aux[g,a,i] else np.nan for a in range(n)] for g in range(7)] for i in range(2)])
    assert np.isfinite(seq).all() and np.isfinite(aux).all()
    shape_only=[b for b in groups if b['g']<6 and len(b['a'])>=2]
    assert len(shape_only)==30 and sum(len(b['a'])*(len(b['a'])-1)//2 for b in shape_only)==141
    old=[(b[0],b[1],b[2],list(b[3]),list(b[4])) for b in oldgroups]
    assert all((q['g'],*q['reference'],q['a'],q['y'])==v for q,v in zip([q for q in groups if q['g']<6],old))
    extra=np.full((1,len(genes)),np.nan);file=ROOT/'raw/seventh.npz'
    if file.exists():
        ff=np.load(file);lookup=dict(zip(ff['genes'],ff['expr']));extra[0]=[lookup.get(g,np.nan) for g in genes]
    np.savez_compressed(ROOT/'panel.npz',names=np.array(names),genes=np.array(genes),x=np.vstack([x,extra]),p=np.vstack([p,extra*np.nan]),m=np.vstack([m,extra*np.nan]),seq=seq,aux=aux)
    dump('groups.json',groups)
    return dict(names=names,actions=n,genes=len(genes),n_seventh=int(np.isfinite(extra).sum()),groups=[sum(b['g']==g and len(b['a'])>1 for b in groups) for g in range(7)])
if __name__=='__main__':print(prepare())
