"""Condition three exchangeable descendants, freezing every pairwise prediction in the control."""
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path("core").resolve()))
from src.world.lineage import CloneFateReference

base=Path("/root/autodl-tmp/lcw_second_dynamics.iSPvq3sb/pair")
external=Path("/root/autodl-tmp/lcw_origin_information50_20261203/panels")


def maxent(p,j):
    t=p[:,None,None]*p[None,:,None]*p[None,None,:]
    for step in range(2500):
        t*=np.divide(j,t.sum(2),out=np.ones_like(j),where=t.sum(2)>0)[:,:,None]
        t*=np.divide(j,t.sum(1),out=np.ones_like(j),where=t.sum(1)>0)[:,None,:]
        t*=np.divide(j,t.sum(0),out=np.ones_like(j),where=t.sum(0)>0)[None,:,:]
        if step%10==0:
            err=max(np.abs(t.sum(k)-j).max() for k in range(3))
            if err<5e-10:break
    err=max(np.abs(t.sum(k)-j).max() for k in range(3))
    assert err<2e-7,err
    return t,err


def run():
    out={};records={};limits={"max_pair_margin_difference":0.,"max_conditional_error":0.,"max_order_error":0.}
    for label in ("DMSO-A","DMSO-B","UM171-A","UM171-B","CellTag","G-csf"):
        f=np.load(base/(label+"-forecast.npz"));tr,te=f["train"],f["test"]
        if label in ("CellTag","G-csf"):
            a=np.load(external/(label+".npz"))
            y=(a["rep"].sum(1) if label=="CellTag" else np.rint(a["y"]*a["future_n"][:,None]))
            y=y[y.sum(1)>=2]
        else:y=np.load(base/"umbilical.npz")["y"]
        assert np.array_equal(y,y.astype(int))
        ref=CloneFateReference.fit(y[tr])
        values=[];saved=[]
        for i,idx in enumerate(te):
            n=y[idx].astype(int); total=n.sum()
            if total<3:continue
            pi=f["marginal fixed/own/p"][i];s=ref.condition(pi/pi.sum());j=s.pair();p=s.marginal()
            t,err=maxent(p,j);limits["max_pair_margin_difference"]=max(limits["max_pair_margin_difference"],err)
            scores=np.zeros(2)
            for x in np.flatnonzero(n):
                e=np.eye(len(p),dtype=int)[x];c=n-e
                for z in np.flatnonzero(c):
                    k=np.eye(len(p),dtype=int)[z];q=s.observe(e).observe(k).marginal()
                    if i%25==0:
                        expected=s.observe(e+k).marginal()
                        analytic=((s.weights*s.components[:,x]*s.components[:,z])@s.components)/j[x,z]
                        limits["max_conditional_error"]=max(limits["max_conditional_error"],np.abs(q-analytic).max())
                        limits["max_order_error"]=max(limits["max_order_error"],np.abs(q-expected).max())
                    v=c-k; wt=(n[x]/total)*(c[z]/(total-1));truth=v/(total-2)
                    scores-=wt*np.array([truth@np.log(q.clip(1e-15)),truth@np.log((t[x,z]/t[x,z].sum()).clip(1e-15))])
            values.append(scores);saved.append(idx)
        v=np.array(values);diff=v[:,0]-v[:,1]
        rg=np.random.default_rng(844);sample=rg.integers(len(v),size=(6000,len(v)))
        out[label]=dict(clones=len(v),shared_template=float(v[:,0].mean()),same_pair_maximum_entropy=float(v[:,1].mean()),
                        difference=float(diff.mean()),paired_clone_interval=np.quantile(diff[sample].mean(1),[.025,.975]).tolist())
        records[label+"/loss"]=v;records[label+"/clone"]=np.array(saved)
        print(label,out[label],flush=True)
    out["checks"]=limits
    Path("triples.json").write_text(json.dumps(out,indent=2));np.savez_compressed("triples-loss.npz",**records)


if __name__=="__main__":run()
