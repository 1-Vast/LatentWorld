from collections import defaultdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist,pdist
from scipy.special import softmax

BASE=Path("/root/autodl-tmp")
OLD=BASE/"lcw_local_action.RNwjVz3O"
IRIS=BASE/"lcw_v5_report10_20261203/history"
GEO=BASE/"lcw_time_core_ba8d2e46/project/research/2026-12-01-predictive-state/sequence-audit/source"
VOC=BASE/"lcw_corpora_20261204/catalog/genes.tsv"


def a375(genes):
    source=next(GEO.glob("*TPM.xlsx"))
    x=np.log1p(pd.read_excel(source).set_index("gene").loc[genes])
    methods=defaultdict(list); archive={}
    for train,test in [(1,2),(2,1)]:
        def value(r,k):return x[f"S{r}_A375_{k}"].to_numpy()
        first=value(train,"IBET726"); mid=value(test,"IBET726")
        start=value(test,"NC"); first_move=first-value(train,"NC")
        prior=np.ones(1)
        delta=(value(train,"726_Oxa")-value(train,"IBET726W"))[None,:]
        truth=value(test,"726_Oxa")-value(test,"IBET726W")
        preds={"same-info fitted affine direct":delta.mean(0),"common":delta.mean(0),"zero":np.zeros_like(truth)}
        for name,obs in [("observed",mid),("predicted",start+first_move),("skip",None),("wrong training observation",first)]:
            posterior=prior if obs is None else softmax(np.log(prior)-((first[None,:]-obs)**2).mean(1))
            preds[name]=posterior@delta
        preds["frozen direct cross-gene"]=delta[0]*(1+.25*np.tanh(mid-first))
        for name,pred in preds.items():
            methods[name].append(float(np.sqrt(np.mean((pred-truth)**2))))
            archive[str(test)+"/"+name]=pred
        archive[str(test)+"/truth"]=truth
    np.savez_compressed("a375-pred.npz",**archive)
    return dict(genes=len(genes),training_templates_per_fold=1,reported_repeats=2,parents=1,
                scores={k:float(np.mean(v)) for k,v in methods.items()},
                prior_scores_exactly_reproduced=bool(np.isclose(json.loads((OLD/"A375.json").read_text())["scores"]["other repeat branch"]["mean"],np.mean(methods["common"]),rtol=0,atol=1e-14)),
                sha256=sha256(source.read_bytes()).hexdigest())


def distance(x,y):
    ref=pdist(y,"sqeuclidean")
    scale=np.median(ref[ref>0]) if np.any(ref>0) else 1.
    return cdist(x,y,"sqeuclidean")/scale


def iris(genes):
    source=IRIS/"iris_condition_counts.npz";raw=np.load(source)
    meta=pd.read_csv(next(IRIS.glob("*.csv.gz"))).sort_values("barcode_number")
    terms=["TgfB","BMP","Wnt","RA","Fgf","Shh"]
    F,A=[meta[[pre+k for k in terms]].to_numpy() for pre in ("step2_","step3_")]
    idx={k:i for i,k in enumerate(raw["genes"])}
    measured=[idx[g] for g in genes if g in idx]
    counts=raw["counts"];z=np.log1p(10000*counts[:,measured]/np.maximum(1,counts.sum(1,keepdims=True)))
    prefix=np.unique(F,axis=0,return_inverse=True)[1];is_mid=(A==-1).all(1);ok=raw["n"]>=10
    mid={prefix[i]:i for i in np.flatnonzero(is_mid&ok)}
    rows=np.flatnonzero(~is_mid & ok & np.isin(prefix,list(mid)))
    archive=np.load(OLD/"iris-arrays.npz")
    result=defaultdict(lambda:defaultdict(list));out={};pairs=set();equal=0.;n=0
    for key in sorted(k[:-5] for k in archive if k.endswith("/rows")):
        te=archive[key+"/rows"];hold=sorted(set(prefix[te]));tr=rows[~np.isin(prefix[rows],hold)]
        groups,first,ix,number=np.unique(prefix[tr],return_index=True,return_inverse=True,return_counts=True)
        trmid=z[[mid[g] for g in groups]]
        init=-distance(F[te],F[tr[first]])
        act=-distance(A[te],A[tr])
        mean=softmax(init,axis=1)@trmid
        seen=z[[mid[g] for g in prefix[te]]]
        wrong=z[[mid[next(h for h in hold if h!=g)] for g in prefix[te]]]
        pred={"strong direct archived":archive[key+"/direct"],"common archived":archive[key+"/common"],"zero":np.zeros_like(z[te])}
        for name,obs in [("observed",seen),("open",mean),("skip",None),("other prefix observation",wrong)]:
            logw=init if obs is None else init-distance(obs,trmid)
            belief=softmax(logw,axis=1)
            raw_weights=belief[:,ix]*np.exp(act)/number[ix]
            v=(raw_weights/raw_weights.sum(1,keepdims=True))@z[tr]
            direct=softmax(logw[:,ix]+act-np.log(number[ix]),axis=1)@z[tr]
            equal=max(equal,float(abs(v-direct).max()));pred[name]=v
            if name=="observed":pred["same information joint kernel"]=direct
        out[key+"/rows"]=te;out[key+"/truth"]=z[te]
        for k,v in pred.items():
            out[key+"/"+k]=v
            for i,j in combinations(range(len(te)),2):
                if prefix[te[i]]==prefix[te[j]]:
                    err=(v[i]-v[j])-(z[te[i]]-z[te[j]])
                    result[k][int(prefix[te[i]])].append(float(np.sqrt(np.mean(err**2))))
                    if k=="observed":
                        pairs.add(tuple(sorted([int(te[i]),int(te[j])])));n+=1
    np.savez_compressed("iris-pred.npz",**out)
    return dict(genes=len(measured),paths=len(rows),distinct_prefixes=len(set(prefix[rows])),
                scored_prefixes=len(result["zero"]),distinct_pairs=len(pairs),overlapping_pair_records=n,
                scores={k:float(np.mean([np.mean(v) for v in by.values()])) for k,by in result.items()},
                max_explicit_filter_vs_direct_kernel_error=equal,
                sha256=sha256(source.read_bytes()).hexdigest())


if __name__=="__main__":
    genes=pd.read_csv(VOC,sep="\t").gene_id.to_numpy()
    result=dict(A375=a375(genes),IRIS=iris(genes))
    Path("results.json").write_text(json.dumps(result,indent=2,allow_nan=False))
