"""Independently score full held menus and held-scaffold submenus in physical units."""
from pathlib import Path
import json
import numpy as np
from scipy.stats import rankdata,spearmanr
from model import partition

def unit(y,p):
    good=np.isfinite(y)&np.isfinite(p)
    if good.sum()<3:return None
    y=y[good];p=p[good];o=np.argsort(-p,kind='stable');delta=y.max()-y[o[0]]
    i,j=np.triu_indices(len(y),1);pairs=np.sign((p[i]-p[j])*(y[i]-y[j]))
    return dict(regret=delta,top3=y.max()-y[o[:3]].max(),hit=float(delta<1e-9),pairs=np.mean(.5+.5*pairs),mse=np.mean((p-y)**2),best_opportunity=float(y.max()-y.mean()),count=len(y))

def score_block(y,p):
    units=[v for a,b in zip(y,p) if (v:=unit(a,b)) is not None]
    if not units:return None
    keys=units[0];m={k:float(np.mean([u[k] for u in units])) for k in keys}
    m['patients']=len(units);m['rmse']=np.sqrt(m.pop('mse'))
    return m

def contrast(y,p,q):
    dif=[];wins=tie=0
    for yr,x,z in zip(y,p,q):
        ax=unit(yr,x);az=unit(yr,z)
        if ax is None or az is None:continue
        dif.append(ax['regret']-az['regret'])
        wins+=int(ax['regret']<az['regret']-1e-12);tie+=int(abs(dif[-1])<=1e-12)
    dif=np.array(dif);rng=np.random.default_rng(2004)
    boots=np.mean(rng.choice(dif,(3000,len(dif)),replace=True),axis=1)
    return dict(delta=float(dif.mean()),patient_bootstrap_95=np.quantile(boots,[.025,.975]).tolist(),n=len(dif),wins=wins,ties=tie)

def main():
    result={};verify={}
    for mode in ['double','patient']:
        file=Path('final')/(mode+'.npz')
        if not file.exists():continue
        allp=np.load(file)
        for src in ['tupro','beat']:
            d=np.load(src+'.npz');y=d['y'];names=[k.split('/')[1] for k in allp.files if k.startswith(src+'/')]
            pred={k:allp[src+'/'+k] for k in names}
            groups=partition(d['scaf'],3,'scaffold-v1');row={}
            row['full']={k:score_block(y,x) for k,x in pred.items()}
            row['paired']={k:contrast(y,pred['transport'],v) for k,v in pred.items() if k!='transport'}
            row['reference_direct']=contrast(y,pred['direct'],pred['swap_reference_direct'])
            row['few_scaffolds']={str(j):{k:score_block(y[:,groups==j],v[:,groups==j]) for k,v in pred.items()} for j in range(3)}
            result[src+'/'+mode]=row
        verify[mode]={}
        for rerun in ['replay-final','poison-final']:
            check=Path(rerun)/(mode+'.npz')
            if check.exists():
                r=np.load(check)
                verify[mode][rerun]={'arrays':len(r.files),'maxabs':max(float(abs(r[k]-allp[k]).max()) for k in r.files)}
    Path('scores.json').write_text(json.dumps(result,indent=2))
    Path('verify.json').write_text(json.dumps(verify,indent=2))

if __name__=='__main__':main()

