"""Score frozen functional gene coordinates on two completely held-out donors and repeat cultures."""
from collections import defaultdict
from itertools import product
from pathlib import Path
import json
import sys
import numpy as np

SOURCE=Path("/root/autodl-tmp/lcw_temporal_lineage.TiIUlxdk/bridge")
sys.path.insert(0,str(SOURCE))
import filter as bridge

def models(t,groups,q,test_groups):
    for (family,config),v in bridge.curves(t,groups,q,test_groups):
        if family in ("filter","baseline","plain","extra direct","first only","future only"):
            yield family,config,v
    for mode,lam,carry in product(("linear","rbf","diag"),(.1,1.,10.),(0.,.5,1.)):
        key=(mode,lam,carry)
        z=bridge.direct(t[:,0],t[:,1],q,key)
        v=bridge.direct(t[:,1],t[:,2],z,key)
        yield "ordinary two-step",str(key),v

def rmse(v):return float(np.sqrt(np.square(v).mean()))
def cos(u,v):return float((u@v)/max(np.linalg.norm(u)*np.linalg.norm(v),1e-12))

def test(d,idx_mid,idx_end,genes):
    g=d["don"];role=d["roles"];allx=d["data"][:,[0,idx_mid,idx_end]]
    valid=np.isfinite(allx[:,:,0]).all(1)
    held=np.unique(g[role=="B"]); assert len(held)==2
    inp=np.flatnonzero(valid & (~np.isin(g,held)) & (role=="A"))
    test=np.flatnonzero(np.isin(g,held)&valid)
    assert len(test)==4 and set(g[inp]).isdisjoint(g[test])
    t,y=allx[inp],allx[test]
    val=defaultdict(list)
    for tr,te in bridge.splits(g[inp]):
        for family,config,v in models(t[tr],g[inp][tr],t[te,0],g[inp][te]):
            val[family,config].extend(np.sqrt(np.square(v-t[te,2]).mean(1)).tolist())
    choice={f:min((k for fam,k in val if fam==f),key=lambda k:np.mean(val[f,k])) for f,_ in val}
    pred={f:z for f,k,z in models(t,g[inp],y[:,0],g[test]) if choice[f]==k}
    idx=np.array([np.flatnonzero((g[test]==u)&(role[test]!=v))[0] for u,v in zip(g[test],role[test])])
    ix=np.array([list(d["genes"]).index(k) for k in genes])
    assert len(ix)==23
    res={};oracle={}
    for key,pp in pred.items():
        p=pp[:,ix];truth=y[:,2,ix]
        res[key]={"fitted":choice[key],"own_all":rmse(p-truth),"other_repeat_all":rmse(p[idx]-truth),
                  "own_4_rows":[rmse(z) for z in p-truth],"cross_4_rows":[rmse(z) for z in p[idx]-truth],
                  "group_equal_mean_RMSE":float(np.mean([rmse(z) for z in p-truth])),
                  "cross_group_equal_mean_RMSE":float(np.mean([rmse(z) for z in p[idx]-truth]))}
    for person in held:
        a,b=[np.where((g[test]==person)&(role[test]==key))[0][0] for key in ("A","B")]
        end=y[:,2,ix]-t[:,2,ix].mean(0)
        inc=y[:,2,ix]-y[:,0,ix]-(t[:,2,ix]-t[:,0,ix]).mean(0)
        def signed(table):
            u,v=table[a],table[b]
            return {"same_sign_genes":int((u*v>0).sum()),"mean_A":float(u.mean()),"mean_B":float(v.mean()),
                    "same_sign_program":bool(u.mean()*v.mean()>0),"cosine":cos(u,v)}
        oracle[person]={"level":signed(end),"change_from_own_start":signed(inc)}
    effect={}
    for key,x in [("end",y[:,2,ix]),("change",y[:,2,ix]-y[:,0,ix])]:
        aa,bb=[x[(g[test]==held[0])&(role[test]==q)][0]-x[(g[test]==held[1])&(role[test]==q)][0] for q in ["A","B"]]
        effect[key]={"donor1_minus_donor2_same_sign_genes":int((aa*bb>0).sum()),
                     "donor_difference_cosine":cos(aa,bb),"program_mean_donor_gap_A":float(aa.mean()),"program_mean_donor_gap_B":float(bb.mean())}
    return {"hours":d["times"][[0,idx_mid,idx_end]].tolist(),"n_train_donors":len(set(g[inp])),"prediction_test_rows":d["ids"][test].tolist(),
            "models":res,"actual_individual_deviations":oracle,"actual_between_donor_differences":effect},dict(pred,truth=y[:,2],ids=d["ids"][test],genes=d["genes"],selected=ix)

if __name__=="__main__":
    d=dict(np.load("tcell.npz"));frozen=json.loads(Path("program-frozen.json").read_text())
    out={}
    for t,m in [(24,12),(48,24)]:
        stats,pred=test(d,list(d["times"]).index(m),list(d["times"]).index(t),frozen["genes"])
        out[str(t)]=stats;np.savez_compressed(f"IFNG-{t}-pred.npz",**pred)
    Path("IFNG-res.json").write_text(json.dumps(out,indent=2))
