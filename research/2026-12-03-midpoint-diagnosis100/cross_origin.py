"""Retained human-lung cross-origin diagnostic with immutable prior-study common predictions."""
from pathlib import Path
import itertools,json,pickle,sys
from types import SimpleNamespace
import numpy as np
from panel import expr,load
from test_actions import panelmean
from experiment import OUT,assess,digest,dump,summarize

OLD=Path("/root/autodl-tmp/lcw_stage2_core100_20261203")
LUNG=Path("/root/autodl-tmp/lcw_functional_branch30_20261203")
sys.path.append(str(OLD))


def main():
    lines,genes,acts,x,par,mid,groups,_=load(LUNG)
    ok=np.flatnonzero(np.isfinite(par).all(1)&np.isfinite(mid).all(1))
    tables=panelmean(groups,len(lines),len(acts))
    path=LUNG/"raw/dtp_rna.gz"
    if not path.exists():path=LUNG/"raw/dtpRNA.get.gz"
    headers,g=expr(path)
    all_expr=np.stack([g[name] for name in genes],axis=1)
    replicates=[]
    for i in ok:
        m=all_expr[[k for k,s in enumerate(headers) if s.startswith(lines[i]+"_osi_DTP_")]]
        assert len(m)==3
        replicates.append(m-par[i])
    d=SimpleNamespace(ids=[lines[i] for i in ok],s=par[ok],delta=mid[ok]-par[ok],reps=replicates,
                      protocol=np.array(["osimertinib"]*len(ok)),y=tables[ok])
    menus={i:[(ids,u) for line,_,_,ids,u in groups if line==ok[i] and len(ids)>=2] for i in range(len(ok))}
    pairs=list(itertools.combinations(range(len(lines)),2))
    lock=json.loads((OUT/"lock.json").read_text())
    prior=np.load(OLD/"results/predictions.npz")
    raw={};all_reports=[];diags=[];frozen={}
    for k,he in enumerate(itertools.combinations(range(len(ok)),2)):
        tr=np.setdiff1d(np.arange(len(ok)),he);he=np.array(he)
        fi=pairs.index(tuple(ok[he]))
        priorfile=OLD/"results/weights"/f"lung_{fi}.pkl"
        checkpoint=pickle.loads(priorfile.read_bytes())
        assert set(checkpoint["train"]).isdisjoint(ok[he])
        n=len(acts);dummy=np.zeros((n,4))
        b=checkpoint["model"].predict(np.eye(n),dummy,dummy,shared=True)[:,0]
        for gi,(original,_,_,ids,u) in enumerate(groups):
            if original in ok[he] and len(ids)>=2:
                assert np.max(abs(b[ids]-prior[f"lung_{fi}_{original}_{gi}_shared"][:,0]))<1e-9
        frozen[str(k)]=digest(b)
        rr,dd=assess(d,tr,he,d.y,b,lock,"lung"+str(k),raw,menus)
        all_reports.append(rr);diags.extend(dd)
    result={}
    for lane in all_reports[0]:
        result[lane]={}
        for name in all_reports[0][lane]:
            by={}
            for i in d.ids:
                vals=[r[lane][name][i] for r in all_reports if i in r[lane][name]]
                by[i]={k:np.mean([u[k] for u in vals]) for k in vals[0]}
            result[lane][name]=dict(means={k:np.mean([u[k] for u in by.values()]) for k in next(iter(by.values()))},by_origin=by)
    np.savez_compressed(OUT/"lung_predictions.npz",**raw)
    dump("lung.json",dict(models=result,source_averages=diags,frozen_baseline_hashes=frozen,lines=d.ids))
    print({k:v["means"]["regret"] for k,v in result["mixed"].items()})


if __name__=="__main__":main()
