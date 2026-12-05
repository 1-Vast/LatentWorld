"""Array reproducibility, direct-source checks, and unchanged predictions after label replacement."""
from pathlib import Path
import hashlib
import sys
import json
import numpy as np
from scipy.stats import pearsonr
from score import krr

def main():
    d=np.load('panel.npz');z=np.load('fit/forecast.npz')
    rec={}
    for name in ['replay','poison']:
        other=np.load(name+'/forecast.npz');n=0;v=0.
        for k in z.files:
            if k=='real_other_runs':continue
            a=z[k];n+=a.size;v=max(v,float(np.max(abs(a-other[k]))))
        rec[name]={'arrays':len(z.files)-1,'entries_with_functional_padding':n,'maxabs':v}
    ix=d['indices'];P=d['pairs'][ix];gold=d['gold'];feat=d['y'][:,ix].mean(0)
    expected=np.load('fit/functional-predictions.npz')['each_ingredient/measured_RNA'];out=np.zeros(len(ix))
    for term in np.unique(P):
        te=(P==term).any(1);changed=gold.copy();changed[te]=12345.
        out[te]+=krr(feat[~te],feat[te],changed[~te])/2
    rec['functional_poison_maxabs']=float(max(abs(expected-out)))
    raw=d['author'];u=gold-gold.mean();v=raw-raw.mean();independent=(u@v)/np.linalg.norm(u)/np.linalg.norm(v)
    rec['source_pearson_independent_difference']=float(abs(independent-pearsonr(gold,raw).statistic))
    rec['gene_ids_unique']=bool(len(set(d['genes']))==len(d['genes']))
    rec['pairs_unique']=bool(len(set(map(tuple,d['pairs'])))==len(d['pairs']))
    rec['rna_file_hash']=hashlib.sha256(Path('raw-matrix.csv.gz').read_bytes()).hexdigest()
    Path('verification.json').write_text(json.dumps(rec,indent=2));print(rec)
if __name__=='__main__':main()

