"""Link independently measured RNA and sequential growth curves at cell-line level."""
import csv,gzip,itertools
from collections import defaultdict
from pathlib import Path
import numpy as np
from sheets import rows

def expr(path):
    with gzip.open(path,"rt") as f:
        it=csv.reader(f,delimiter="\t")
        header=next(it)[1:]
        out={}
        for line in it:
            if len(line)!=len(header)+1:continue
            try:v=np.array(line[1:],dtype=float)
            except ValueError:continue
            if np.isnan(v).any():continue
            out[line[0]]=np.logaddexp2(0,np.clip(v,-40,25))
    return np.array(header),out

def load(root):
    raw=Path(root)/"raw"
    file=raw/"dtp_rna.gz"
    if not file.exists():file=raw/"dtpRNA.get.gz"
    h,gen=expr(file)
    stocks={}
    for f in sorted(raw.glob("*_LUNG.tsv.gz")):
        key=f.name.split("_")[0].replace("NCIH","H")
        with gzip.open(f,"rt") as inp:
            stocks[key]={k:np.log2(1+max(0,float(v))) for k,v in csv.reader(inp,delimiter="\t")}
    lines=sorted(stocks)
    # CCLE symbol schema, independent of expression values or growth endpoints.
    genes=sorted(set(gen).intersection(*(set(g) for g in stocks.values())))
    x=np.array([[stocks[k][g] for g in genes] for k in lines])
    y=np.array([gen[g] for g in genes]).T
    def meanrna(line,condition):
        ids=[i for i,k in enumerate(h) if k.startswith(line+"_"+condition+"_")]
        if ids: assert len(ids)==3,(line,condition,ids)
        return y[ids].mean(0) if ids else np.full(len(genes),np.nan)
    par=np.stack([meanrna(k,"DMSO") for k in lines])
    mid=np.stack([meanrna(k,"osi_DTP") for k in lines])
    seq=[r for r in list(rows(raw/"dtp2.xlsx"))[2:] if len(r)>8 and str(r[4]).lower()=="sequential"]
    by=defaultdict(set)
    for r in seq:
        if all(isinstance(r[j],(int,float)) and np.isfinite(r[j]) for j in (2,5,6,7)) and r[5]>0:
            by[r[0]].add((r[1].strip(),float(r[2])))
    candidates=sorted(set.intersection(*by.values()))
    keyed=defaultdict(lambda:defaultdict(list))
    usable=0
    for r in seq:
        k=(str(r[1]).strip(),r[2])
        if r[0] not in lines or k not in candidates or not all(isinstance(r[j],(int,float)) for j in (5,6,7)) or r[5]<=0:continue
        idx=lines.index(r[0])
        keyed[idx,r[5],r[7]][candidates.index(k)].append(1-float(r[6])/r[5])
        usable+=1
    groups=[]
    for (line,c1,c2),data in sorted(keyed.items()):
        keys=sorted(data)
        groups.append((line,c1,c2,np.array(keys),np.array([np.median(data[d]) for d in keys])))
    return lines,genes,candidates,x,par,mid,groups,dict(input_rows=len(seq),eligible_rows=usable,all_lines=sorted(by))

def ridge(x,y,reg=1.):
    gram=x@x.T
    penalty=max(float(np.trace(gram)/max(1,len(x))),1e-6)*reg
    return x.T@np.linalg.solve(gram+penalty*np.eye(len(x)),y)

def encode(x,par,mid,train,own=False):
    paired=np.array([g for g in train if np.isfinite(mid[g]).all()],dtype=int)
    assert len(paired)>=2
    reference=np.vstack([par[paired],mid[paired]])
    ix=np.argsort(-reference.mean(0),kind="stable")[:256]
    ref=reference[:,ix]; center=ref.mean(0)
    _,_,v=np.linalg.svd(ref-center,full_matrices=False)
    v=v[:4]
    if len(v)<4:v=np.pad(v,((0,4-len(v)),(0,0)))
    scale=np.maximum(((ref-center)@v.T).std(0),.2)
    basis=v.T/scale
    # Only the training lines estimate the platform offset and transition weights.
    xp=x[:,ix].copy()
    offset=par[paired][:,ix].mean(0)-xp[paired].mean(0)
    xp=xp+offset
    if own:
        xp=par[:,ix].copy()
    src=(xp-center)@basis
    obs=(mid[:,ix]-center)@basis
    local=(par[:,ix]-center)@basis
    change=obs[paired]-local[paired]
    mu=src[paired].mean(0)
    coef=ridge(src[paired]-mu,change-change.mean(0))
    z=src+change.mean(0)+(src-mu)@coef
    return z,obs,xp,dict(ix=ix,center=center,basis=basis,offset=offset,mu=mu,delta=change.mean(0),coef=coef)
