"""Remove changing lineage mixture before estimating individual developmental pace."""
from pathlib import Path
import json
from collections import defaultdict
import numpy as np
from test_speed import histories,fit,prediction,sampling,trends,direct


def profiles(d,training):
    w,z=np.split(d["summary"],2,axis=1)
    days=d["time"];media=d["media"]
    # Each clone contributes one composition per available visit. One average clone regularizes rare limbs.
    baseline=(z[training].sum(0)+.5)/(w[training].sum(0)+1)
    def curve(ids):
        by={t:(z[sub].sum(0)+baseline)/(w[sub].sum(0)+1)
            for t in np.unique(days[ids]) if len(sub:=ids[days[ids]==t])}
        grid=sorted(by)
        return np.array([np.interp(days,grid,[by[t][j] for t in grid]) for j in range(w.shape[1])]).T
    global_curve=curve(training);out=global_curve.copy()
    for m in set(media[training]):
        rr=training[media[training]==m];mask=media==m
        sub=curve(rr);out[mask]=sub[mask]
    return out


def main():
    d=dict(np.load("groups.npz"))
    if Path("gene-bags.npz").exists():
        with np.load("gene-bags.npz") as z:d["rna"]=z["rna"]
    tag="rna" if "rna" in d else "states"
    bank=histories(d);rows=np.array([r[j:j+3] for r in bank for j in range(len(r)-2)])
    group=d["patient"][rows[:,0]];truth=d["value"][rows[:,2]];w,z=np.split(d["summary"],2,axis=1)
    testrec=defaultdict(dict);domrec={};full={}
    for p in sorted(set(group)):
        train=np.where(group!=p)[0];test=np.where(group==p)[0]
        paths=[r for r in bank if d["patient"][r[0]]!=p];training=np.concatenate(paths)
        U=profiles(d,training)
        residual=d["value"]-(U*w).sum(1)
        fields=np.column_stack([np.ones(len(U)),-U])
        tmp=dict(d,value=residual,s2=np.maximum(0.,np.einsum("ij,ijk,ik->i",fields,d["cov"],fields)))
        mu=trends(tmp,training);se=sampling(tmp,training)
        r=rows[test];U2=U[r[:,2]]; pred={};wp={}
        for lab,both in (("open",False),("updated",True)):
            probs,_=direct(d,rows,train,test,both,w[rows[:,2]])
            wp[lab]=probs/np.maximum(1e-12,probs.sum(1,keepdims=True))
            pred["branch mix "+lab]=(wp[lab]*U2).sum(1)
            prediction0,_=direct(d,rows,train,test,both)
            pred["direct "+lab]=prediction0
        for name in ("fixed speed","changing speed"):
            pars,_=fit(tmp,paths,training,name,mu,se)
            y,old,gain,_=prediction(tmp,r,mu,se,name,pars)
            full[str(p)+"/"+name+" previous innovation"]=old
            full[str(p)+"/"+name+" carry"]=gain
            for read in ["open","updated"]:
                pred[name+" within branch "+read]=np.clip(pred["branch mix "+read]+y[read],0,1)
            pred[name+" within branch skip speed"]=np.clip(pred["branch mix updated"]+y["skip speed"],0,1)
        # The branch is chosen from the actual earliest visit; no terminal purity filter.
        mainbranch=np.argmax(w[rows[:,0]],axis=1)
        D=z.shape[1];selected=d["summary"][rows[:,2],D+mainbranch]
        base,_=direct(d,rows,train,test,False,selected)
        enhanced,_=direct(d,rows,train,test,True,selected)
        domrec[str(p)]=dict(n=len(r),open=float(np.mean((selected[test]-base)**2)),
            updated=float(np.mean((selected[test]-enhanced)**2)))
        for k,v in pred.items():
            score=(v-truth[test])**2
            testrec[k][str(p)]=float(np.mean(score))
            full[str(p)+"/"+k]=v
        full[str(p)+"/truth"]=truth[test];full[str(p)+"/rows"]=r
    summaries={k:{"rmse":float(np.sqrt(np.mean(list(v.values())))),"per_experiment":{g:x**.5 for g,x in v.items()}} for k,v in testrec.items()}
    out=dict(scores=summaries,origin_selected_mass_times_progress=domrec)
    np.savez_compressed("adjusted-"+tag+".npz",**full)
    Path("adjusted-"+tag+".json").write_text(json.dumps(out,indent=2));print({k:round(v["rmse"],5) for k,v in summaries.items()})


if __name__=="__main__":main()
