"""Attach frozen fresh or initial native population encoders to the locked functional benchmark."""
import argparse
from collections import Counter,defaultdict
import csv
import gzip
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np
import torch
from adapter import Fold,KernelFit
from run import coefficients,deploy,write
from verify import describe,diffs,menu

BASE=Path('/root/autodl-tmp/lcw_midstate150_20261203')
LUNG=Path('/root/autodl-tmp/lcw_functional_branch30_20261203')
sys.path.insert(0,str(BASE/'working'))
from src.world.config import WorldConfig
from src.world.model import LatentWorld


def get_inputs(path,lines,genes):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    cfg=WorldConfig(**{**ck['config'],'paired_prediction_weight':.25})
    m=LatentWorld(cfg)
    m.load_state_dict(ck['weights'])
    m.eval()
    symbols=ck['symbols']
    count=Counter(symbols); real=set(genes)
    files=sorted((LUNG/'raw').glob('*_LUNG.tsv.gz'))
    lookup={p.name.split('_')[0].replace('NCIH','H'):p for p in files}
    normalized=[]; distinct=[]; checksums={}
    for line in lines:
        tab=defaultdict(list)
        p=lookup[line]
        checksums[line]=hashlib.sha256(p.read_bytes()).hexdigest()
        with gzip.open(p,'rt') as h:
            for name,value in csv.reader(h,delimiter='\t'):
                tab[name].append(float(value))
        # Some sources repeat symbols. For a positive abundance denominator use the source rows;
        # ambiguous input coordinates are later masked for all compared lines.
        denom=sum(max(0,v) for values in tab.values() for v in values)
        assert denom>0
        measured={name for name,values in tab.items() if len(values)==1}
        distinct.append(measured)
        normalized.append({name:np.log1p(1e4*max(0,values[0])/denom) for name,values in tab.items() if len(values)==1})
    use=np.array([count[s]==1 and s in real and all(s in z for z in distinct) for s in symbols])
    assert use.sum()>0
    v=np.zeros((len(lines),len(use)),np.float32)
    used=np.asarray(symbols)[use]
    values=np.array([[tab[s] for s in used] for tab in normalized])
    v[:,use]=((values-ck['mu'].numpy()[use])/ck['sd'].numpy()[use]).clip(-8,8)
    observed=torch.from_numpy(np.broadcast_to(use,(len(lines),1,len(use))).copy())
    with torch.no_grad():
        z=m.normalize(m.encoder(torch.from_numpy(v)[:,None],observed)[0])[:,0].numpy()
    assert np.isfinite(z).all()
    return z,v[:,use],dict(checkpoint=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                            genes_in_schema=len(use),genes_matched=int(use.sum()),latent_width=z.shape[1],
                            overlap_sha256=hashlib.sha256('\n'.join(used).encode()).hexdigest(),
                            raw_file_sha256=checksums,rounded_entries_at_clip=float(np.mean(abs(v[:,use])>=8)))


def direct_predict(x,y,tr,q,choice):
    fraction,kernel,reg=choice
    width=max(1,round(fraction*x.shape[1]))
    cols=np.argsort(-x[tr].var(0),kind='stable')[:width]
    model=KernelFit(x[tr][:,cols],y[tr],reg,kernel)
    return model(x[q][:,cols])


def select_direct(x,y,tr,menus):
    opts=list(itertools.product((.125,.25,.5,.75,1),('linear','quadratic','rbf'),(.05,.25,1,4,24)))
    losses=[]
    for choice in opts:
        byline=[]
        for g in tr:
            p=direct_predict(x,y,tr[tr!=g],[g],choice)[0]
            byline.append(np.mean([menu(v,p[a])['rmse'] for a,v in menus[g]]))
        losses.append(np.mean(byline))
    return opts[int(np.argmin(losses))]


def measure(folder):
    p=np.load('lung.npz'); r=p['replicate']; raw=p['x']; lines=p['lines']
    reps=r[:,1]-r[:,0]; mid=reps.mean(1)
    func=json.loads(Path('menus.json').read_text())
    action_n=1+max(row[2] for row in func)
    y=np.array([[np.median([v for _,gi,ai,v in func if gi==g and ai==a]) for a in range(action_n)] for g in range(len(raw))])
    y-=y.mean(1,keepdims=True)
    groups=defaultdict(list)
    menus=defaultdict(list)
    for block,g,a,v in func:groups[g,block].append((a,v))
    for (g,block),v in groups.items():
        if len(v)>1:
            a,u=zip(*v);menus[g].append((np.array(a),np.array(u)))
    logs=json.loads(Path('lock.json').read_text())
    ws=[np.mean([coefficients(f['rounds'],tag) for f in logs],axis=0) for tag in ('open','direct')]
    variants={'raw':None}; data={}
    for key in ('initial','rna','paired'):
        z,v,receipt=get_inputs(BASE/folder/f'{key}-natural.pt',lines,p['genes'])
        if 'matched' in variants:np.testing.assert_array_equal(variants['matched'],v)
        variants[key]=z; variants['matched']=v; data[key]=receipt
    out=Path('predictions')/folder
    out.mkdir(exist_ok=True)
    report={}
    compare={}
    for key,opening in variants.items():
        rec=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
        selected=[]; rawdiff=0.
        for f,pair in enumerate(itertools.combinations(range(6),2)):
            q=np.array(pair);tr=np.setdiff1d(np.arange(6),q)
            ix=np.argsort(-raw[tr].mean(0),kind='stable')[:128]
            x=raw[:,ix] if opening is None else opening
            fold=Fold(x,mid[:,ix],y,reps[:,:2,ix],tr)
            pred=deploy(fold,q,*ws)
            if key=='raw':
                archive=np.load(f'predictions/lung{f}.npz')
                rawdiff=max(rawdiff,max(np.max(abs(pred[k]-archive[k])) for k in ('open','skip','common','direct')))
            choice=select_direct(x,y,tr,menus)
            selected.append(choice)
            pred['direct_target']=direct_predict(x,y,tr,q,choice)
            np.savez_compressed(out/f'{key}-{f}.npz',**pred,q=q,cols=ix,tr=tr)
            for i,g in enumerate(q):
                j=1-i
                local={s:pred[s][i] for s in ('open','skip','direct','common','direct_target')}
                local['swapped']=pred['skip'][i]+pred['effect'][j]
                if np.isfinite(pred['restart'][i]).all():
                    local['restart']=pred['restart'][i]
                    for name in ('open','common','skip','direct_target'):local[name+'_matched']=pred[name][i]
                    if np.isfinite(pred['restart'][j]).all():
                        local['own_measured_pair']=pred['restart'][i]
                        local['wrong_measured_pair']=pred['skip'][i]+pred['measured'][j]
                for s,pot in local.items():
                    scored=[menu(v,pot[a]) for a,v in menus[g]]
                    for met in scored[0]:rec[met][s][g].append(np.mean([o[met] for o in scored]))
        report[key]=dict(selections=selected,metrics={met:{s:describe(values) for s,values in table.items()} for met,table in rec.items()},
                         rmse_open_vs_swap=diffs(rec['rmse'],'open','swapped'),
                         regret_open_vs_direct=diffs(rec['regret'],'open','direct_target'))
        compare[key]=rec
        if key=='raw':assert rawdiff==0
    comparison={}
    for key in ('raw','matched','initial','rna'):
        comparison[key]={met:diffs({'a':compare['paired'][met]['open'],'b':compare[key][met]['open']},'a','b')
                         for met in ('rmse','regret','hit')}
    write(f'pretrained-{folder}.json',dict(genes_available=len(p['genes']),lines=lines.tolist(),mapping=data,
                                           groups=sum(map(len,menus.values())),report=report,paired_minus_other=comparison))
    print(folder,{k:(round(d['metrics']['rmse']['open']['mean'],6),round(d['metrics']['regret']['open']['mean'],6)) for k,d in report.items()},flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('checkpoint_folder',choices=('pilot','run','selected'))
    torch.set_num_threads(1)
    measure(parser.parse_args().checkpoint_folder)
