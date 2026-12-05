"""Test pathway-local nonlinear action responses on real drug and ligand sequences."""
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import json
import re
import numpy as np
import pandas as pd

BASE=Path("/root/autodl-tmp")
VOC=BASE/"lcw_corpora_20261204/catalog/genes.tsv"
PATH=BASE/"latentcellworld_phase4_r2_20261130/resources/reactome98/Ensembl2Reactome.txt"
IRIS=BASE/"lcw_v5_report10_20261203/history"
A375=BASE/"lcw_time_core_ba8d2e46/project/research/2026-12-01-predictive-state/sequence-audit/source"
TERMS=["TgfB","BMP","Wnt","RA","Fgf","Shh","ribosome","repair"]
PATTERNS=[r"tgf.?beta|tgfbr|transforming growth factor beta",r"\bbmp|bone morphogenetic",
          r"\bwnt|beta.catenin",r"retinoic acid|retinoid|retinol",r"\bfgfr|fibroblast growth factor",
          r"hedgehog|\bsmoh?\b|\bptch",r"rrna|ribosom.{0,15}biogen|rna polymerase i\b",
          r"nucleotide excision|fanconi|interstrand cross.?link"]


def programs():
    genes=pd.read_csv(VOC,sep="\t").gene_id.to_numpy();catalog={g:i for i,g in enumerate(genes)}
    mask=np.zeros((len(TERMS),len(genes)),bool);terms=defaultdict(set)
    pat=list(map(re.compile,PATTERNS))
    with PATH.open() as f:
        for row in f:
            t=row.rstrip("\n").split("\t")
            if len(t)!=6 or t[-1]!="Homo sapiens" or t[0] not in catalog:continue
            for j,p in enumerate(pat):
                if p.search(t[3].lower()):
                    mask[j,catalog[t[0]]]=True;terms[j].add(t[3])
    return genes,mask,{k:sorted(terms[j]) for j,k in enumerate(TERMS)}


def permute(mask,base,seed):
    rng=np.random.default_rng(seed);ids=np.arange(len(base))
    for ix in np.array_split(np.argsort(base,kind="stable"),10):ids[ix]=rng.permutation(ix)
    return mask[:,ids]


def a375(voc,prior):
    df=pd.read_excel(next(A375.glob("*TPM.xlsx"))).set_index("gene")
    use=np.flatnonzero(np.isin(voc,df.index));mask=prior[:,use]
    x=np.log1p(df.loc[voc[use]])
    def values(rep):return [x[f"S{rep}_A375_{c}"].to_numpy() for c in ("NC","IBET726","IBET726W","726_Oxa")]
    scores=defaultdict(list);num=0
    for tr,te in ((1,2),(2,1)):
        b,m,w,y=values(tr);b2,m2,w2,y2=values(te);template=y-w;target=y2-w2
        predmid=b2+(m-b);obs=m2-predmid
        read=lambda M,delta:template*(1+.25*M*np.tanh(delta))
        predictions={"zero":np.zeros_like(y),"other repeat branch":template,"half template":.5*template,
           "predicted local":read(mask[6],predmid-(b2+(m-b))),
           "skip first group update":template,"measured ribosome":read(mask[6],obs),
           "measured repair":read(mask[7],obs),"measured no locality":read(np.ones_like(obs),obs),
           "same information direct":template+.25*np.tanh(m2-m)*(template)}
        for k,z in predictions.items():scores[k].append(float(np.sqrt(np.mean((target-z)**2))))
        scores["random ribosome"].append(float(np.mean([
             np.sqrt(np.mean((target-read(permute(mask,b,s)[6],obs))**2)) for s in range(50)])))
        num+=len(target)
    return dict(genes=len(use),coverage=mask.sum(1).tolist(),independent_parent=1,reported_repeats=2,
                matched_reverse_pairs=0,branch="I-BET726 72 h then oxaliplatin 72 h minus withdrawal 72 h",
                scores={k:dict(mean=float(np.mean(v)),by_held_repeat=v) for k,v in scores.items()})


def fit_ridge(f,y,weight,lam):
    mu=np.average(f,axis=0,weights=weight);avg=np.average(y,axis=0,weights=weight)
    x=f-mu;wy=weight[:,None]*(y-avg)
    coef=np.linalg.solve((x.T*weight)@x+lam*np.eye(x.shape[1]),x.T@wy)
    return lambda n:(n-mu)@coef+avg


def compose(F,A,Y,M,Z,S,tr,te,mask,lam,mode="local"):
    t=np.unique(S[tr],return_index=True)[1]
    mid=tr[t];b=M[mid].mean(0);sc=np.maximum(np.std(M[mid],axis=0),.15);ref=np.tile(b,(len(mid),1))
    states=np.vstack((ref,M[tr]));actions=np.vstack((F[mid],A[tr]))
    yy=np.vstack((M[mid],Y[tr]));stage=np.r_[np.zeros(len(mid)),np.ones(len(tr))]
    weights=np.r_[np.ones(len(mid)),[1./np.sum(S[tr]==k) for k in S[tr]]]
    masks=mask if mode!="dense" else np.ones_like(mask)
    def features(st,act,second):
        s=np.tanh((st-b)/sc)@mask.T/np.maximum(mask.sum(1),1)
        return np.column_stack((np.asarray(second),act,act*s))
    raw=features(states,actions,stage);coef=[]
    patterns,inv=np.unique(masks.T,axis=0,return_inverse=True)
    for j,pattern in enumerate(patterns):
        cols=np.r_[np.ones(7,bool),pattern]
        use=inv==j;target=yy[:,use]-.5*(states[:,use]-b[use])
        coef.append((use,cols,fit_ridge(raw[:,cols],target,weights,lam)))
    def push(st,act,second):
        f=features(st,act,second);z=.5*(st-b)
        for use,c,p in coef:z[:,use]+=p(f[:,c])
        return z
    initial=np.broadcast_to(b,(len(te),len(b)))
    first=push(initial,F[te],np.zeros(len(te)))
    return {k:push(z,A[te],np.ones(len(te))) for k,z in
            (("open",first),("skip",initial),("measured",M[te]))}


def direct(F,A,Y,S,tr,te,lam,rad,common=False):
    ff=np.c_[A] if common else np.c_[F,A,(F[:,:,None]*A[:,None,:]).reshape(len(F),-1)]
    if rad:
        dist=np.square(ff[:,None]-ff[tr]).sum(2)
        ff=np.c_[ff,np.exp(-dist/max(1,np.mean(dist[tr])))]
    w=np.array([1/np.sum(S[tr]==j) for j in S[tr]])
    return fit_ridge(ff[tr],Y[tr],w,lam)(ff[te])


def iris(voc,p):
    raw=np.load(IRIS/"iris_condition_counts.npz");meta=pd.read_csv(next(IRIS.glob("*.csv.gz"))).sort_values("barcode_number")
    assert len(meta)==len(raw["n"])
    f,a=[meta[[pre+k for k in TERMS[:6]]].to_numpy() for pre in ("step2_","step3_")]
    use=np.flatnonzero(np.isin(voc,raw["genes"]));idx={k:i for i,k in enumerate(raw["genes"])}
    counts=raw["counts"];z=np.log1p(10000*counts[:,[idx[voc[i]] for i in use]]/np.maximum(1,counts.sum(1,keepdims=True)))
    mask=p[:6,use];S0=np.unique(f,axis=0,return_inverse=True)[1]
    alive=raw["n"]>=10;ends=np.all(a==-1,1);mid={S0[i]:i for i in np.flatnonzero(alive&ends)}
    rows=np.flatnonzero(alive&~ends&np.isin(S0,list(mid))); S=S0[rows]
    F,A,Y,M=f[rows],a[rows],z[rows],z[[mid[g] for g in S]]
    branches=[s for s in np.unique(S) if (S==s).sum()>=2]
    reverse=[(i,j) for i,j in combinations(range(len(rows)),2) if np.array_equal(F[i],A[j])
             and np.array_equal(A[i],F[j]) and not np.array_equal(F[i],A[i])]
    raw_reverse=[(i,j) for i,j in combinations(np.flatnonzero(~ends),2) if np.array_equal(f[i],a[j])
             and np.array_equal(a[i],f[j]) and not np.array_equal(f[i],a[i])]
    folds=set(combinations(branches,2))
    for i,j in reverse:folds.add(tuple(sorted((S[i],S[j]))))
    scoring=defaultdict(lambda:defaultdict(list));order=defaultdict(list);pred={}
    def trials(fam,ta,ev,mask):
        for lam in (.1,1.,10.):
            if fam in ("common","direct"):
                for rad in (False,True):yield (lam,rad),direct(F,A,Y,S,ta,ev,lam,rad,fam=="common")
            else:yield (lam,False),compose(F,A,Y,M,z,S,ta,ev,mask,lam,fam)["open"]
    def branch_errors(out,te):
        err=defaultdict(list)
        for i,j in combinations(range(len(te)),2):
            u,v=te[i],te[j]
            if S[u]==S[v]:err[S[u]].append(np.sqrt(np.mean(((out[i]-out[j])-(Y[u]-Y[v]))**2)))
        return err
    for h1,h2 in sorted(folds):
        te=np.flatnonzero(np.isin(S,[h1,h2]));tr=np.flatnonzero(~np.isin(S,[h1,h2]));best={}
        for fam in ("common","direct","local","dense"):
            cv=defaultdict(list)
            for u in branches:
                v=tr[S[tr]==u];t=tr[S[tr]!=u]
                if len(v)<2:continue
                for k,pr in trials(fam,t,v,mask):cv[k].extend(np.mean(i) for i in branch_errors(pr,v).values())
            best[fam]=min(cv,key=lambda c:np.mean(cv[c]))
        result={"zero":np.zeros_like(Y[te])}
        for fam,(lam,rad) in best.items():
            if fam in ("common","direct"):result[fam]=direct(F,A,Y,S,tr,te,lam,rad,fam=="common")
            else:
                for k,v in compose(F,A,Y,M,z,S,tr,te,mask,lam,fam).items():result[fam+" "+k]=v
        for j in range(20):
            rnd=permute(mask,M[tr].mean(0),1024+j)
            result["random "+str(j)]=compose(F,A,Y,M,z,S,tr,te,rnd,best["local"][0])["open"]
        for fam,pr in result.items():
            famkey=fam if not fam.startswith("random") else "random 20"
            if (h1,h2) in set(combinations(branches,2)):
                for u,vals in branch_errors(pr,te).items():scoring[famkey][int(u)].append(float(np.mean(vals)))
            for i,j in reverse:
                if {S[i],S[j]}!={h1,h2}:continue
                d=pr[np.where(te==i)[0][0]]-pr[np.where(te==j)[0][0]]
                order[famkey].append(float(np.sqrt(np.mean((d-(Y[i]-Y[j]))**2))))
            if not fam.startswith("random"):
                pred[f"{h1}-{h2}/{fam}"]=pr.astype(np.float32)
        pred[f"{h1}-{h2}/rows"]=rows[te]
    np.savez_compressed("iris-arrays.npz",**pred)
    return dict(genes=len(use),links=len(rows),prefixes=len(np.unique(S)),branching_prefixes=len(branches),
        distinct_branch_pairs=int(sum(len(list(combinations(np.flatnonzero(S==s),2))) for s in branches)),
        untreated_origin_observed=False,coverage=mask.sum(1).tolist(),raw_reversals=len(raw_reverse),eligible_reversals=len(reverse),
        reversals=[rows[[u,v]].tolist() for u,v in reverse],order_rmse={k:float(np.mean(v)) for k,v in order.items()},
        branch_rmse={k:dict(mean=float(np.mean([np.mean(x) for x in sc.values()])),
                              by_prefix={str(i):float(np.mean(v)) for i,v in sc.items()}) for k,sc in scoring.items()})


if __name__=="__main__":
    gene,masks,items=programs()
    Path("programs.json").write_text(json.dumps({k:dict(genes=gene[masks[j]].tolist(),pathways=items[k])
                                                  for j,k in enumerate(TERMS)},indent=2))
    out=a375(gene,masks);Path("A375.json").write_text(json.dumps(out,indent=2))
    out=iris(gene,masks);Path("IRIS.json").write_text(json.dumps(out,indent=2))
