"""Biological replicate RNA positive control. No second-action labels are used."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re,gzip
import requests,numpy as np,pandas as pd
from direction import dump,sha

def main():
    raw=Path('raw');blocks=gzip.open(raw/'GSE255958.soft.gz','rt').read().split('^SAMPLE = ')[1:];jobs=[]
    for s in blocks:
        title=re.search(r'!Sample_title = (.*)',s)[1].strip()
        pat=re.fullmatch(r'(PC9|H3122) (.+) rep (\d+)',title)
        if not pat:continue
        url=re.search('!Sample_supplementary_file_1 = (.*)',s)[1].strip().replace('ftp://','https://')
        jobs.append((*pat.groups(),url))
    def get(row):
        line,condition,rep,url=row;p=raw/url.split('/')[-1]
        if not p.exists():
            resp=requests.get(url,timeout=70);resp.raise_for_status();p.write_bytes(resp.content)
        v=pd.read_csv(p,sep='\t',usecols=['gene_id','TPM']).set_index('gene_id').TPM
        return np.log1p(v),dict(line=line,condition=condition,rep=int(rep),url=url,sha=sha(p))
    with ThreadPoolExecutor(6) as ex:out=list(ex.map(get,jobs))
    x=pd.concat([v for v,m in out],axis=1,join='inner').to_numpy().T
    meta=[m for v,m in out];g=np.array([m['line'] for m in meta]);c=np.array([m['condition'] for m in meta]);r=np.array([m['rep'] for m in meta])
    rng=np.random.default_rng(733);summ={}
    for line in sorted(set(g)):
        distances=[];seen=[];pred=[];ctrl=[]
        for k in sorted(set(r[g==line])):
            tr=(g==line)&(r!=k);te=(g==line)&(r==k)
            cols=np.argsort(-x[tr].var(0),kind='stable')[:512];ref=x[tr][:,cols];y=x[te][:,cols];lab=c[tr];cats=sorted(set(lab))
            def predict(labels):
                centers=np.stack([ref[labels==a].mean(0) for a in cats]);ds=((y[:,None,:]-centers[None,:,:])**2).mean(-1)
                return np.array(cats)[ds.argmin(1)]
            pred.extend(predict(lab));seen.extend(c[te]);perm=[]
            for _ in range(200):
                scrambled=lab.copy()
                for n in set(r[tr]):scrambled[r[tr]==n]=rng.permutation(scrambled[r[tr]==n])
                perm.append(np.mean(predict(scrambled)==c[te]))
            ctrl.extend(perm)
        summ[line]=dict(samples=len(seen),conditions=sorted(set(seen)),correct=int(np.sum(np.array(pred)==seen)),shuffled_accuracy=float(np.mean(ctrl)))
    dump('rna_control.json',dict(summary=summ,sources=meta))
    print(summ)
if __name__=='__main__':main()

