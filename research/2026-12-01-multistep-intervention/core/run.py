"""Two physical intervals with production transition calls, held-out orders and a memory falsifier."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from src.world.transition import ProgramAnchoredTransition

NAMES = "0AB"
SEEN = ("00","A0","B0","0A","0B","AA","BB")
PLANS = (*SEEN,"AB","BA")
SIGN = np.array([0.,1.,-1.])


def tensors(value):
    return torch.as_tensor(np.asarray(value), dtype=torch.float64)


def make_core(drift, offsets, contexts, gains, biases):
    dim = len(offsets)
    cfg = SimpleNamespace(latent=dim, groups=dim, width=2, action_dim=2, neighbors=1, spatial_effect=False)
    model = ProgramAnchoredTransition(cfg).double().eval()
    for p in model.parameters():
        p.zero_()
    model.drift_program.copy_(tensors(drift))
    model.drift_context.bias.copy_(tensors(offsets))
    model.drift_context.weight.copy_(tensors(contexts))
    model.self_action[0].weight[:2,:2] = torch.eye(2,dtype=torch.float64)
    hidden = 1/(1+np.exp(-1))
    model.self_action[2].weight.copy_(tensors(np.column_stack(
        [np.r_[np.arctanh(gain),bias]/hidden for gain,bias in zip(gains,biases)])))
    return model


def core_step(model, z, u, c, previous_code):
    state = tensors(np.asarray(z).reshape(len(u),1,-1))
    action = tensors(np.stack((u==1,u==2), axis=-1)[:,None])
    context = tensors(np.stack((c,previous_code),axis=-1))
    out = model(state,torch.ones((len(u),1),dtype=torch.bool),action,torch.zeros_like(action),
                context=context,source_kind="pretreatment",spatial_mode="off")
    return out["node_mean"].numpy()[:,0,:]


def true_model(world):
    if world=="M1":
        return make_core([[0]], [0], [[.1,0]], [[-.4],[.6]], [[1.],[-.7]])
    return make_core([[0.,0.],[.8,0.]], [0.,0.], [[.1,0.],[0.,0.]],
                     [[0.,.2],[0.,-.2]], [[.4,1.],[.4,-1.]])


def explicit(world, s, z, c):
    """Independent augmented affine operators on [x, h, external context, 1]."""
    ident = np.eye(4)
    operators = {}
    for n, action in enumerate(NAMES):
        mat = ident.copy()
        if world=="M1":
            mat[0] = [[1,0,.1,0],[.6,0,.1,1],[1.6,0,.1,-.7]][n]
        else:
            mat[0] = [1,.8,.1,0 if n==0 else .4]
            mat[1] = [0,1+[0,.2,-.2][n],0,SIGN[n]]
        operators[action] = mat
    x = np.vstack((z, np.zeros_like(z), c, np.ones_like(z)))
    first = operators[s[0]] @ x
    final = operators[s[1]] @ first
    return first[0], final[0]


def make_data(rng, world, train):
    plans = SEEN if train else PLANS
    k = 32 if train else 96
    source = rng.normal(loc=0 if train else .5, size=k)
    external = rng.normal(loc=0 if train else -.25,size=k)
    model = true_model(world)
    rows = defaultdict(list)
    for s in plans:
        x = rng.normal(size=k) if train else source
        c = rng.normal(size=k) if train else external
        u,v = (np.full(k,NAMES.index(a),dtype=int) for a in s)
        z = x[:,None] if world=="M1" else np.column_stack((x,np.zeros(k)))
        m = core_step(model,z,u,c,np.zeros(k))
        y = core_step(model,m,v,c,np.zeros(k))
        exact_m, exact_y = explicit(world,s,x,c)
        np.testing.assert_allclose(m[:,0], exact_m,rtol=0,atol=3e-14)
        np.testing.assert_allclose(y[:,0], exact_y,rtol=0,atol=3e-14)
        for key,val in dict(x=x,c=c,u=u,v=v,mid=m[:,0],end=y[:,0],plan=np.repeat(s,k)).items():
            rows[key].append(val)
    return {key:np.concatenate(v) for key,v in rows.items()}


def direct_design(data, horizon, ordered):
    x,c,u,v = (data[k] for k in ("x","c","u","v"))
    n = len(x)
    indicators = [np.ones(n)]
    if horizon==1:
        indicators += [u==1,u==2]
    elif ordered:
        indicators += [u==1,u==2,v==1,v==2,(u==1)&(v==1),(u==2)&(v==2)]
    else:
        indicators += [(u==1).astype(float)+(v==1), (u==2).astype(float)+(v==2)]
    indicators = np.stack(indicators,axis=1)
    return np.concatenate((indicators,indicators*x[:,None],indicators*c[:,None]),axis=1)


def fit_direct(train,test,mid,end,ordered):
    def predict(h,y):
        features = direct_design(train,h,ordered)
        return direct_design(test,h,ordered) @ np.linalg.lstsq(features,y,rcond=None)[0]
    return predict(1,mid),predict(2,end)


def fit_shared(train, mid, end, history):
    n = len(mid)
    z = np.r_[train["x"],mid]
    a = np.r_[train["u"],train["v"]]
    c = np.tile(train["c"],2)
    f = np.stack((np.ones(2*n),z,c,a==1,a==2,z*(a==1),z*(a==2)),axis=1)
    if history:
        f = np.column_stack((f,np.r_[np.zeros(n),SIGN[train["u"]]]))
    par = np.linalg.lstsq(f,np.r_[mid,end],rcond=None)[0]
    assert np.linalg.matrix_rank(f)==len(par) and np.max(np.abs(par[5:7]))<1
    model = make_core([[par[1]-1]], [par[0]], [[par[2],par[7] if history else 0]],
                      [[par[5]],[par[6]]], [[par[3]],[par[4]]])
    return model,par.tolist()


def predictions(model,data,mode):
    x,c,u,v = (data[k] for k in ("x","c","u","v"))
    if mode=="drop_context":
        c = np.zeros_like(c)
    first = core_step(model,x,u,c,np.zeros_like(c))[:,0]
    mid = data["mid"].copy() if mode in ("measured_midpoint","wrong_midpoint") else first.copy()
    if mode=="wrong_midpoint":
        for s in PLANS:
            mask = data["plan"]==s
            mid[mask] = np.roll(mid[mask],1)
    previous = SIGN[u] if mode!="wrong_history" else -SIGN[u]
    return first,core_step(model,mid,v,c,previous)[:,0]


def rms(arr):
    return float(np.sqrt(np.mean(arr*arr)))


def evaluate(data,pair):
    first,y = pair
    err = y-data["end"]
    idx = {s:(data["plan"]==s) for s in PLANS}
    ood = idx["AB"]|idx["BA"]
    true_order = data["end"][idx["AB"]] - data["end"][idx["BA"]]
    fitted_order = y[idx["AB"]] - y[idx["BA"]]
    def factorial(values, first_action, final_action):
        return (values[idx[first_action+final_action]]-values[idx[first_action+"0"]]
                -values[idx["0"+final_action]]+values[idx["00"]])
    interaction_ab, interaction_ba = (factorial(data["end"],*s) for s in ("AB","BA"))
    predicted_ab, predicted_ba = (factorial(y,*s) for s in ("AB","BA"))
    return {"first_rmse":rms(first-data["mid"]),"seen_rmse":rms(err[~ood]),"unseen_order_rmse":rms(err[ood]),
            "all_terminal_rmse":rms(err),"contrast_rmse":rms(fitted_order-true_order),
            "contrast_mean":float(fitted_order.mean()),"truth_contrast_mean": float(true_order.mean()),
            "factorial_ab_rmse":rms(predicted_ab-interaction_ab),"factorial_ba_rmse":rms(predicted_ba-interaction_ba),
            "difference_of_interactions_rmse":rms((predicted_ab-predicted_ba)-(interaction_ab-interaction_ba)),
            "by_schedule":{s:rms(err[m]) for s,m in idx.items()}}


def study(seed,world):
    trainseed,testseed,noiseseed = np.random.SeedSequence(seed).spawn(3)
    train = make_data(np.random.default_rng(trainseed),world,True)
    test = make_data(np.random.default_rng(testseed),world,False)
    noise = np.random.default_rng(noiseseed).normal(size=(2,len(train["x"])))
    result = {}
    for sigma in (0.,.15):
        m,y = [train[key] + sigma*noise[i] for i,key in enumerate(("mid","end"))]
        joint,par = fit_shared(train,m,y,False)
        pred = {mode:predictions(joint,test,mode) for mode in ("recursive","measured_midpoint","wrong_midpoint","drop_context")}
        pred["direct_horizon"] = fit_direct(train,test,m,y,True)
        pred["stateless_counts"] = fit_direct(train,test,m,y,False)
        params = {"state_only":par}
        if world=="M2":
            mem,hpar = fit_shared(train,m,y,True)
            params["with_history"] = hpar
            for mode in ("recursive","measured_midpoint","wrong_midpoint","wrong_history","drop_context"):
                pred["history_"+mode] = predictions(mem,test,mode)
        result[str(sigma)] = {"methods":{name:evaluate(test,model) for name,model in pred.items()},"fit_coefficients":params}
    ab = test["plan"]=="AB"
    ba = test["plan"]=="BA"
    aa = test["plan"]=="AA"
    expected = (.32+.1*test["c"][ab]) if world=="M1" else np.full(ab.sum(),1.6)
    observed = test["end"][ab] - test["end"][ba]
    assert np.max(np.abs(observed-expected)) < 3e-14
    target = {s:test["end"][test["plan"]==s] for s in PLANS}
    f_ab = target["AB"]-target["A0"]-target["0B"]+target["00"]
    f_ba = target["BA"]-target["B0"]-target["0A"]+target["00"]
    theory_ab = .6-.24*test["x"][ab] if world=="M1" else np.zeros_like(f_ab)
    theory_ba = .28-.24*test["x"][ba] if world=="M1" else np.zeros_like(f_ba)
    factorial_err = max(np.max(np.abs(f_ab-theory_ab)),np.max(np.abs(f_ba-theory_ba)))
    assert factorial_err < 3e-14
    if world=="M2":
        np.testing.assert_allclose(test["mid"][aa], test["mid"][ba],rtol=0,atol=1e-13)
        np.testing.assert_allclose(test["end"][aa] - test["end"][ba], 1.6,rtol=0,atol=1e-13)
    distinct = np.column_stack((test["x"][ab],test["c"][ab],observed,expected))
    return {"train_trajectories":len(train["x"]),"tested_starts":int(ab.sum()),
            "observed_labels_per_method":2*len(train["x"]),
            "input_sha256":hashlib.sha256(np.column_stack([train[k] for k in ("x","c","u","v","mid","end")]).tobytes()
                + distinct.tobytes()+noise.tobytes()).hexdigest(),
            "contrast_check_max_abs":float(np.max(np.abs(observed-expected))),"factorial_check_max_abs":float(factorial_err),
            "observed_difference_of_interactions_mean":float(np.mean(f_ab-f_ba)),
            "paired_contrast_examples":distinct[:5].tolist(),"regimes":result}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=HERE/"results.json")
    dest=parser.parse_args().out
    torch.set_num_threads(1)
    with torch.no_grad():
        all_runs={w:[study(seed,w) for seed in (6201,6202,6203)] for w in ("M1","M2")}
    means={}
    for world,runs in all_runs.items():
        means[world]={}
        for level,rec in runs[0]["regimes"].items():
            rows = {}
            for method,metrics in rec["methods"].items():
                samples = [run["regimes"][level]["methods"][method] for run in runs]
                rows[method]={name:float(np.mean([item[name] for item in samples])) for name in metrics if name!="by_schedule"}
                rows[method]["by_schedule"]={s:float(np.mean([item["by_schedule"][s] for item in samples])) for s in PLANS}
            means[world][level]=rows
    files=[Path(__file__),HERE/"PROTOCOL.md",ROOT/"src/world/transition.py"]
    result={"hashes":{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
            "versions":{"numpy":np.__version__,"torch":torch.__version__},"means":means,"seeds":all_runs,
            "training_schedules":SEEN,"test_schedules":PLANS,"seeds_in_order":[6201,6202,6203]}
    dest.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    for w,levels in means.items():
        for noise,rows in levels.items():
            print(w,noise,{m:round(row["unseen_order_rmse"],5) for m,row in rows.items()})


if __name__=="__main__":
    main()
