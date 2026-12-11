import json
from pathlib import Path

import numpy as np

from data import Panel
from estimator import Study
from geometry import observable_basis
from rounds import direct


SEEDS=(12,35,44,86,104,217,390,489)
CASES=("common_only","predictable_irrelevant","hidden_relevant","origin_effect_only","visible_relevant","visible_interaction")


def generator(case,seed):
    rng=np.random.default_rng(seed)
    p=Panel.__new__(Panel)
    n=54
    units=8
    a=np.tile(np.repeat([0,1],2),n*units)
    plate=np.repeat(np.arange(n),units*4)
    unit=np.repeat(np.arange(n*units),4)
    h=(np.array([24.,48.,72.])[(plate//3)%3])
    label=plate%3
    offset=rng.normal(scale=.55,size=n)
    g=rng.normal(scale=.55,size=n*units)+offset[np.arange(n*units)//units]
    hidden=rng.normal(scale=.34,size=n*units)
    origin=np.column_stack([8+g,.3+rng.normal(scale=.15,size=n*units),.3+rng.normal(scale=.2,size=n*units)])
    first=.55*g+.04*hidden if case in ("predictable_irrelevant","visible_relevant","visible_interaction") else hidden
    noise2=rng.normal(scale=.18,size=n*units)
    noise3=rng.normal(scale=.1,size=n*units)
    true_mid=np.column_stack([first,noise2,noise3])[unit]+np.column_stack([.10*np.log(h/24),.04*label,.02*label])
    if case in ("hidden_relevant","visible_relevant"):
        effect=-.10+1.15*first
    elif case=="visible_interaction":
        effect=-.10+.4*first+1.1*first*g
    elif case=="origin_effect_only":
        effect=-.10+.65*g
    else:
        effect=np.full(n*units,-.10)
    ybase=.25*np.log(h/24)+.1*label
    if case!="common_only":
        ybase+=.18*first[unit]
    y=ybase+(a-.5)*effect[unit]+rng.normal(scale=.04,size=len(a))
    p.x=origin[unit];p.line=label.astype(str);p.lines=np.eye(3)[label]
    p.p=plate.astype(str);p.g=p.p.copy();p.t=h;p.a=a;p.y=y
    p.m=true_mid+rng.normal(scale=.03,size=true_mid.shape)
    p.batch=np.array([str(i//6) for i in plate])
    p.half=(unit%units)%2
    p.well=np.arange(len(y)).astype(str)
    p.dev=np.flatnonzero(plate<36);p.held=np.flatnonzero(plate>=36)
    return p,effect[unit],unit,plate


def permutation(plate,unit,between):
    # Preserve the measurement and factual action slots when sources are permuted.
    within=unit%8
    block=plate//9
    if between:
        # Held plates comprise two repetitions of exactly the same setup.
        origin=np.where(block%2==0,plate+9,plate-9)
        origin=np.where(plate>=36,origin,plate)
    else:
        origin=plate
        within=(within+3)%8
    return (origin*8+within)*4+np.arange(len(plate))%4


def score(p,pred,effect,unit,plate):
    rows=p.held
    delta=pred[:,1]-pred[:,0]
    ys=[]; ps=[]; obs=[]
    for k in np.unique(unit[rows]):
        v=unit==k
        ys.append(effect[v][0])
        ps.append(delta[v].mean())
        obs.append(p.y[v&(p.a==1)].mean()-p.y[v&(p.a==0)].mean())
    ys=np.array(ys).reshape(-1,8);ps=np.array(ps).reshape(-1,8);obs=np.array(obs).reshape(-1,8)
    fy=ys.mean(1);fp=ps.mean(1)
    return dict(true_unit_rmse=np.sqrt(np.mean((ys-ps)**2)),
                true_culture_rmse=np.sqrt(np.mean((fy-fp)**2)),
                paired_observed_unit_rmse=np.sqrt(np.mean((ps-obs)**2)),
                culture_regret=np.mean(np.abs(fy)*(np.signbit(fp)!=np.signbit(fy))),
                centered_unit_rmse=np.sqrt(np.mean(((ys-ys.mean(1,keepdims=True))-(ps-ps.mean(1,keepdims=True)))**2)))


def gram_counterexample(c):
    cfg={**c,"rank":1}
    source=np.vstack([np.eye(3),-np.eye(3)])
    p=np.array([.55,0.,.9]);r=np.array([.55,0.,.9])
    # Axis 0 satisfies all three input criteria; axis 1 only affects decisions.
    slopes=np.array([[.25,0.,0.],[0.,1.,0.]])
    picked=observable_basis(cfg,source,np.ones(6),p,r,slopes)[:,0]
    assert np.argmax(abs(picked))==1
    return dict(triple_positive_axes=[0],dominant_selected_axis=int(np.argmax(abs(picked))),
                direction=(picked/np.linalg.norm(picked)).tolist(),predict=p.tolist(),repeat=r.tolist(),slopes=slopes.tolist())


def main():
    j=json.loads(Path("frozen.json").read_text())
    c=j["world"];dc=j["direct"]["candidate"]
    scores={};records={};all_count=0
    for case in CASES:
        rows=[]
        for seed in SEEDS:
            p,eff,u,plate=generator(case,seed)
            s=Study(p)
            f=s.fit(c,p.dev)
            wrong=permutation(plate,u,False)
            between=permutation(plate,u,True)
            assert np.all(plate[p.held]!=plate[between[p.held]]) and np.array_equal(p.t[p.held],p.t[between[p.held]])
            preds=dict(common=f.common,open=f.open,within_wrong=f.deploy(f.open_z[wrong]),
                       culture_wrong=f.deploy(f.open_z[between]),measured=f.measured,
                       direct=direct(s,dc,p.dev))
            rows.append({k:score(p,v,eff,u,plate) for k,v in preds.items()})
            for k,v in preds.items():records[f"{case}_{seed}_{k}"]=v[p.held]
            records[f"{case}_{seed}_truth"]=eff[p.held]
            all_count+=len(p.held)
        summary={k:{metric:float(np.mean([row[k][metric] for row in rows])) for metric in rows[0][k]} for k in rows[0]}
        comparisons={}
        for k in ("common","within_wrong","culture_wrong","direct","measured"):
            diffs=np.array([row["open"]["true_unit_rmse"]-row[k]["true_unit_rmse"] for row in rows])
            comparisons[k]=dict(open_minus=float(diffs.mean()),MC_se=float(diffs.std(ddof=1)/np.sqrt(len(diffs))),open_wins=int((diffs<0).sum()))
        scores[case]=dict(mean=summary,individual_contrast=comparisons,per_seed=rows)
    vals=np.linspace(-1,1,21)
    mid=.4*vals
    natural_state=.2+.7*mid
    natural_origin=.2+.7*(.4*vals)
    # Assigning a state intervention is allowed only in the synthetic system.
    intervention_gap=(.2+.7*(mid+.3))-natural_origin
    witness=dict(natural_max_abs_difference=float(np.max(np.abs(natural_state-natural_origin))),
                 imposed_midpoint_shift=.3,min_synthetic_effect_difference=float(np.min(intervention_gap)))
    res=dict(cases=scores,seeds=SEEDS,training_cultures_per_run=36,test_cultures_per_run=18,
             held_observation_rows_across_simulations=all_count,
             additive_geometry_counterexample=gram_counterexample(c),observational_equivalence=witness)
    Path("simulation.json").write_text(json.dumps(res,indent=2))
    np.savez_compressed("simulation-predictions.npz",**records)
    for k,v in scores.items():
        print(k,{m:round(metric["true_unit_rmse"],5) for m,metric in v["mean"].items()})


if __name__=="__main__":main()
