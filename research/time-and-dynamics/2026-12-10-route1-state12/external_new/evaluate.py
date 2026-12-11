import argparse
import csv
import gzip
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'filter'))
from run import Q, apply, sortedq, advance

def main():
    here=Path(__file__).resolve().parent
    gz=here/'GSE75748_sc_time_course_ec.csv.gz'
    m=np.load(here.parent/'filter/out/Cuomo_16.npz')
    keys=list(csv.DictReader(open('/root/autodl-tmp/lcw_corpora_20261204/catalog/genes.tsv'),delimiter='\t'))
    axis=[keys[i]['gene_symbol'] for i in m['genes'][:32]]
    assert len(set(axis))==32
    raw={};counts=Counter()
    with gzip.open(gz,'rt') as v:
        r=csv.reader(v);head=next(r)[1:]
        clock=np.array([int(re.fullmatch(r'H9\.(\d+)h(?:b4s)?_\d+',s).group(1)) for s in head])
        total=np.zeros(len(clock));n_genes=0
        for row in r:
            name=row[0];row=np.asarray(row[1:],float);assert np.all(row>=0)
            total+=row;n_genes+=1;counts[name]+=1
            if name in axis:raw[name]=row
    missing=[k for k in axis if counts[k]!=1];print('missing',missing)
    info={'accession':'GSE75748','raw_sha256':hashlib.sha256(gz.read_bytes()).hexdigest(),
          'n_cells':len(head),'n_genes':n_genes,'missing':missing,'stage_cells':{str(i):int((clock==i).sum()) for i in np.unique(clock)}}
    (here/'input_audit.json').write_text(json.dumps(info,indent=2))
    if missing: return
    assert np.all(total>0);x=np.log1p(np.column_stack([raw[v] for v in axis])*10000/total[:,None])
    state={};half={};rows={}
    def quant(z):return np.quantile(z,Q,axis=0).T.flatten()
    for t in sorted(set(clock)):
        ids=np.flatnonzero(clock==t);state[t]=quant(x[ids]);seed=int.from_bytes(hashlib.sha256(('GSE75748/'+str(t)).encode()).digest()[:8],'big')
        pick=np.random.default_rng(seed).choice(ids,16,replace=False);half[t]=quant(x[pick]);rows[t]=pick
    windows=list(zip(sorted(state)[:-2],sorted(state)[1:-1],sorted(state)[2:]))
    p=tuple(m[k] for k in ('input_mean','input_scale','W'))
    pred={};ref=[];traces=[]
    for a,b,c in windows:
        t=np.array([a])/24;tb=np.array([b])/24;h=np.array([b-a])/24;h2=np.array([c-b])/24
        s=state[a][None];prior=advance(p,s,t,h);z=half[b][None]
        fields={'open':prior,'updated':sortedq(prior+m['k_scalar']*(z-prior)),'partial_restart':z,'full_restart':state[b][None]}
        terminal={k:advance(p,v,tb,h2)[0] for k,v in fields.items()}
        for mode in ('direct','direct_mid'):
            f=s if mode=='direct' else np.c_[s,z]
            k=tuple(m[mode+'_'+v] for v in ('mean','scale','W'))
            terminal[mode]=sortedq(s+apply(k,f,t,h+h2))[0]
        terminal['persist_start']=s[0];terminal['persist_partial']=z[0]
        ref.append(state[c]);traces.append({str(k):float(np.sqrt(np.mean((v-state[c])**2))) for k,v in terminal.items()})
        for k,v in terminal.items():pred.setdefault(k,[]).append(v)
    report={'windows':[list(map(int,w)) for w in windows],'window_errors':traces,'average':{k:float(np.mean([v[k] for v in traces])) for k in traces[0]},'score_unit':'one H9 protocol; no matched independent batch in supplied column labels'}
    np.savez_compressed(here/'predictions.npz',**pred,truth=ref,window_times=windows,selected_cells=np.stack(list(rows.values())),gene_axis=np.array(axis))
    (here/'summary.json').write_text(json.dumps(report,indent=2))
    print(report['average'])

if __name__=='__main__':main()
