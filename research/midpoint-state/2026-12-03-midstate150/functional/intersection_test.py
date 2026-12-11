import json
from pathlib import Path

import numpy as np

from data import Panel
from conjunctive import ConjunctiveStudy, MARGINAL, OVERLAP, sufficient_overlap
from geometry import observable_basis
from rounds import groups,summarize
from simulation import CASES,SEEDS,generator,permutation,score


def hand():
    c=json.loads(Path("frozen.json").read_text())["world"]
    p=np.array([.55,0.,.9]);r=np.array([.55,0.,.9]);s=np.array([[.25,0.,0.],[0.,1.,0.]])
    source=np.vstack([np.eye(3),-np.eye(3)])
    additive=observable_basis({**c,"rank":1},source,np.ones(6),p,r,s)
    ops=[np.diag(p**2),np.diag(r),s.T@s/len(s)]
    U,info=sufficient_overlap(ops)
    D=U@U.T
    assert np.allclose(D,np.diag([1,0,0]))
    rng=np.random.default_rng(24822)
    diffs=[]
    for _ in range(64):
        q,_=np.linalg.qr(rng.standard_normal((3,3)))
        rotated=[q.T@op@q for op in ops]
        u,_=sufficient_overlap(rotated)
        diffs.append(float(np.max(np.abs(q.T@D@q-u@u.T))))
    assert max(diffs)<1e-12
    return dict(original_selection=int(np.argmax(abs(additive[:,0]))),new_projector=D.tolist(),
        desired_axis_marginal_evidence=[float(k[0,0]) for k in ops],
        selected_axis_coverage=info["minimum_coverage"],rotation_checks=len(diffs),rotation_max_difference=max(diffs))


def simulate(c):
    summaries={}; arrays={}
    for case in CASES:
        results=[];infos=[]
        for seed in SEEDS:
            p,eff,units,plates=generator(case,seed)
            p.matched_unit=units
            p.repeat_index=np.arange(len(units))%2
            study=ConjunctiveStudy(p);f=study.fit(c,p.dev)
            held=p.held
            scores={}
            for k,z in dict(open=f.open,measured=f.measured,
                     within_wrong=f.deploy(f.open_z[permutation(plates,units,False)]),
                     culture_wrong=f.deploy(f.open_z[permutation(plates,units,True)])).items():
                arrays[f"{case}_{seed}_{k}"]=z[held]
                scores[k]=score(p,z,eff,units,plates)
            infos.append(study.info)
            results.append(scores)
        metrics={model:{k:float(np.mean([r[model][k] for r in results])) for k in results[0][model]} for model in results[0]}
        summaries[case]=dict(mean=metrics,ranks=[i["rank"] for i in infos],evidence_per_seed=infos,per_seed=results)
    np.savez_compressed("intersection-simulations.npz",**arrays)
    return summaries


def actual(c):
    p=Panel()
    s=ConjunctiveStudy(p)
    f=s.fit(c,p.dev)
    arr=np.load("predictions.npz")
    ret={}
    for name,inds in (("Howard",p.serial),("Yang",p.yang)):
        diff=float(np.max(np.abs(f.open[inds]-arr[name+"_common"])))
        assert diff<1e-12
        ret[name]=dict(status=s.info,score=summarize(groups(p,inds,f.open)),max_difference_from_frozen_common=diff)
    # Lung RNA samples connect by cell line and stage. Repeated RNA samples
    # do not identify the RNA and forked response of an individual culture.
    rec=json.loads(Path("lung-records.json").read_text())
    by={}
    for r in rec:
        by.setdefault(r["line"],[]).append(r["metrics"]["common"])
    scores=np.mean([np.mean(v,axis=0) for v in by.values()],axis=0)
    ret["lung"]=dict(status="unknown_within_culture",lines=len(by),
        missing=["physical culture linked from RNA replicates to parallel second-action functional outcomes"],
        score=dict(zip(("contrast_rmse","regret","hit"),scores.tolist())))
    return ret


def main():
    c=json.loads(Path("frozen.json").read_text())["world"]
    value=dict(counterexample=hand(),real=actual(c),synthetic=simulate(c),thresholds=MARGINAL,min_projection_energy=OVERLAP)
    Path("intersection.json").write_text(json.dumps(value,indent=2))
    for k,r in value["synthetic"].items():
        print(k, r["ranks"],round(r["mean"]["open"]["true_unit_rmse"],6),
              round(r["mean"]["measured"]["true_unit_rmse"],6))
    print("axis",value["counterexample"])


if __name__=="__main__":main()
