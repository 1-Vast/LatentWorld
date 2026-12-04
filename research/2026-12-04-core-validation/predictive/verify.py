"""Rebuild endpoint contrasts from technical readings; compute finite-bank attainability."""
import argparse
from itertools import combinations
import json
import os
from pathlib import Path
import pickle

import numpy as np
from scipy.optimize import linprog
from run import panels
from shift_bank import center_menu


def attainable(vertices):
    """Maximize each action's minimum margin over the other actions, over all mixtures."""
    n,k=vertices.shape; margins=[]
    for j in range(k):
        diff=vertices[:,[j]]-vertices[:,np.arange(k)!=j]
        A=np.column_stack((-diff.T,np.ones(k-1)))
        c=np.r_[np.zeros(n),-1.]
        res=linprog(c,A_ub=A,b_ub=np.zeros(k-1),A_eq=[np.r_[np.ones(n),0]],
                    b_eq=[1.],bounds=[(0.,1.)]*n+[(None,None)],method="highs")
        if not res.success:raise ValueError(res.message)
        w=res.x[:-1];score=w@vertices
        assert abs(np.min(score[j]-np.delete(score,j))+res.fun)<2.e-7
        margins.append(-res.fun)
    return np.array(margins)


def run_entry(tag,ids,st,x,m,rep,actions,out,scores):
    st=st.astype(str);ids=ids.astype(str)
    a=np.load(out/f"{tag}.npz"); y=np.nanmean(rep,axis=-1);rows=a["row"]
    np.testing.assert_allclose(a["truth"],y[rows])
    checks=0;maximum=0.;response_replay=0.; records=0;attains=0;none_better=0;oracle=[]
    means={};lo=0;oracle_loss=[];menu_sizes=[];union_changes=0;correct_same_person=0
    g_rows=ids[rows];s_rows=st[rows]; act=np.triu_indices(len(actions),1)
    for key in scores["metrics"]:
        if key.startswith("rna_error"):continue
        e=(a[key][:,act[0]]-a[key][:,act[1]])-(a["truth"][:,act[0]]-a["truth"][:,act[1]])
        inter=np.repeat(np.mean((e[::2]-e[1::2])**2,axis=1),2)
        point=np.mean(e**2,axis=1)
        q=np.isclose(a[key],a[key].max(1,keepdims=True),atol=1e-10,rtol=0)
        loss=a["truth"].max(1)-(q*a["truth"]).sum(1)/q.sum(1)
        for name,v in (("contrast_rmse",point),("interaction_rmse",inter),("regret",loss)):
            macro=np.mean([np.mean([v[(g_rows==g)&(s_rows==s)].mean() for s in np.unique(s_rows[g_rows==g])]) for g in np.unique(g_rows)])
            got=float(np.sqrt(macro) if name.endswith("rmse") else macro)
            maximum=max(maximum,abs(got-scores["metrics"][key][name]));checks+=1
    for f,_ in enumerate(combinations(np.unique(ids),2)):
        file=out/f"{tag}-{f}.pkl"
        if not file.is_file():continue
        with file.open("rb") as fp: banks,tr,te=pickle.load(fp)
        bank=banks["joint"]
        uniq={}
        for pos,row in enumerate(te):
            s=st[row]
            if s not in uniq:
                mask=bank.stage==s
                atoms=bank.readouts[mask]
                vertices=bank.utility[s]+atoms-atoms.mean(0)
                margins=attainable(vertices)
                uniq[s]=(vertices,margins)
            vertices,margins=uniq[s]
            w=bank.step(x[[row]],st[[row]])[0]
            pred=w@vertices
            assert abs(w.sum()-1)<1.e-12
            response_replay=max(response_replay,float(abs(pred-a["joint"][lo+pos]).max()))
            valid=margins>=-1.e-8
            common=a["skip"][lo+pos]
            feasible=y[row,valid].max()
            gap=max(float(y[row].max()-feasible),0.)
            oracle_loss.append(gap)
            none_better+=int(feasible <= y[row,common.argmax()]+1.e-10)
            attains+=int(gap<1.e-9)
            records+=1;menu_sizes.append(int(valid.sum()))
            if np.argmax(pred)!=common.argmax():union_changes+=1
            if np.argmax(pred)!=np.argmax(a["swap"][lo+pos]):correct_same_person+=1
        lo+=len(te)
    assert len(rows)==lo and maximum<1.e-7 and response_replay<1.e-7
    v=np.array(oracle_loss)
    best=float(np.mean([np.mean([v[(g_rows==g)&(s_rows==s)].mean() for s in np.unique(s_rows[g_rows==g])]) for g in np.unique(g_rows)]))
    return dict(scores_checked=checks,max_score_difference=maximum,max_checkpoint_prediction_difference=response_replay,
                fold_menu_rows=records,empirical_best_attainable=attains,unable_to_improve_shared_choice=none_better,
                feasible_actions_range=[min(menu_sizes),max(menu_sizes)],optimistic_oracle_regret=best,
                changed_top1_own_vs_skip=union_changes,changed_top1_own_vs_swap=correct_same_person)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("folder",type=Path);args=p.parse_args()
    out=args.folder.resolve()
    s=json.loads((out/"scores.json").read_text())
    data=list(panels())
    import data as am
    old=Path.cwd();os.chdir(am.BASE/"lcw_stage2_amplitude50_20261204")
    try:_,v=am.ewing()
    finally:os.chdir(old)
    data.append(("A673_later",v.ids,v.context,v.start,v.middle,v.all_doses[:,3],v.acts))
    ret={tag:run_entry(tag,*d,out,s[tag]) for tag,*d in data}
    (out/"verify.json").write_text(json.dumps(ret,indent=2));print(ret)
