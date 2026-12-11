"""Test velocity corrections on the stronger direct and recompute held forecasts independently."""
import json
from pathlib import Path
import numpy as np
from test_speed import trends,sampling,histories,cov


def main():
    d=dict(np.load("groups.npz"));bank=histories(d)
    tag="rna" if Path("gene-bags.npz").exists() else "states"
    stored=np.load("clonal-speed-"+tag+".npz")
    result=json.loads(Path("speed-"+tag+".json").read_text())
    adjust=np.load("adjusted-"+tag+".npz")
    records={};largest=0.;mse={};n=0;all_repeats=0
    for g,setting in result["tuning"].items():
        rows=stored[g+"/rows"];actual=d["value"][rows[:,2]]
        np.testing.assert_allclose(stored[g+"/truth"],actual)
        train=np.concatenate([r for r in bank if d["patient"][r[0]]!=g]);mu=trends(d,train);err=sampling(d,train)
        direct=stored[g+"/direct updated"];e=actual-direct
        t=(d["time"][rows]-d["time"][rows[:,:1]])/4
        corrections={};out={}
        for name in ("fixed speed","fixed curve","changing speed"):
            pp=np.array(setting[name]["par"]);K=cov(pp,t,name)+err[rows][:,:,None]*np.eye(3)
            residual=d["value"][rows[:,:2]]-mu[rows[:,:2]]
            mean=mu[rows[:,2]]+np.einsum("ij,ij->i",K[:,2,:2],np.linalg.solve(K[:,:2,:2],residual[:,:,None])[:,:,0])
            mean=np.clip(mean,0,1)
            directfield=stored[g+"/"+name+" updated"]
            largest=max(largest,abs(mean-directfield).max())
            corrections[name]=mean-stored[g+"/"+name+" skip speed"]
        corrections["changing speed after branch adjustment"]=adjust[g+"/changing speed within branch updated"]-adjust[g+"/changing speed within branch skip speed"]
        corrections["fixed speed after branch adjustment"]=adjust[g+"/fixed speed within branch updated"]-adjust[g+"/fixed speed within branch skip speed"]
        for name,v in corrections.items():
            normal=np.mean((direct+v-actual)**2)
            optimum=max(0,min(3,float(v@e)/max(v@v,1e-12)))
            out[name]=dict(weight_one_mse=float(normal),retrospective_best_positive=float(optimum),
                           optimistic_mse=float(np.mean((direct+v*optimum-actual)**2)))
        tested=np.zeros(len(rows),bool);swapped=[];own=[]
        old=adjust[g+"/changing speed previous innovation"];carry=adjust[g+"/changing speed carry"]
        for i in range(len(rows)):
            valid=(d["media"][rows[:,0]]==d["media"][rows[i,0]])&np.all(d["time"][rows]==d["time"][rows[i]],axis=1)
            valid[i]=False;all_repeats+=sum(valid);tested[i]=valid.any()
            if valid.any():
                swapped.append(float(np.mean((actual[i]-np.clip(direct[i]+carry[i]*old[valid],0,1))**2)))
                own.append(float((actual[i]-np.clip(direct[i]+carry[i]*old[i],0,1))**2))
        rec=dict(n=len(rows),n2=int(np.sum(np.min(d["n"][rows],1)>=2)),matched=int(tested.sum()),
                 branch_adjusted_own_mse=float(np.mean(own)),branch_adjusted_swapped_mse=float(np.mean(swapped)),
                 direct_mse=float(np.mean(e*e)),corrections=out)
        n+=len(rows);records[g]=rec
        for family in result["scores"]:
            k=g+"/"+family
            if k in stored:mse.setdefault(family,[]).append(float(np.mean((actual-stored[k])**2)))
    differences=[abs(np.mean(v)**.5-result["scores"][k]["rmse"]) for k,v in mse.items()]
    assert largest<1e-10 and max(differences)<1e-10
    scores={"strong direct":np.mean([r["direct_mse"] for r in records.values()])**.5}
    for k in next(iter(records.values()))["corrections"]:
        scores[k]=np.mean([r["corrections"][k]["weight_one_mse"] for r in records.values()])**.5
    Path("audit-"+tag+".json").write_text(json.dumps(dict(
        group_equal_rmse=scores,records=records,held_clones=n,all_matched_source_swaps=int(all_repeats),
        independent_covariance_solver_max=float(largest),max_score_difference=float(max(differences))),indent=2))
    print(scores,n,largest)


if __name__=="__main__":main()
