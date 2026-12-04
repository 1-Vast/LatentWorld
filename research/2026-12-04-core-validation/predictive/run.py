"""Compare weights learned from training cultures, holding two complete lineages out."""
import argparse
import json
import os
import pickle
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

from shift_bank import ShiftBank,center_menu,kernel,ridge

ARCHIVE=Path("/root/autodl-tmp")
OLD=ARCHIVE/"lcw_branch_function_20261204.WfLjz3"
sys.path.append(str(OLD))
sys.path.append(str(ARCHIVE/"lcw_stage2_direction100_20261204"))
from fit import panels
from score import assess


def stage_center(x,stage,tr):
    ref=np.stack([x[tr[stage[tr]==s]].mean(0) for s in stage])
    return x-ref,ref


def direct(x,y,stage,tr,te,reg=1.,nonlinear=False):
    source,_=stage_center(x,stage,tr)
    target,mean=stage_center(y,stage,tr)
    scale=np.maximum(x[tr].std(0),.2)
    return mean[te]+ridge(source[tr]/scale,center_menu(target[tr]),source[te]/scale,reg,nonlinear)


def tuned_direct(x,y,ids,stage,tr,te):
    # Cache source-only Grams once per inner fold even for a whole transcriptome.
    penalties=(.1,1.,10.)
    errors=[]
    for g in np.unique(ids[tr]):
        ii=tr[ids[tr]!=g]; val=tr[ids[tr]==g]
        val=val[np.isin(stage[val],stage[ii])]
        if not len(val):
            continue
        allowed=np.r_[ii,val]
        xx=x[allowed];yy=y[allowed];ss=stage[allowed]
        a=np.arange(len(ii));b=np.arange(len(ii),len(allowed))
        source,_=stage_center(xx,ss,a)
        target,base=stage_center(yy,ss,a)
        source/=np.maximum(xx[a].std(0),.2)
        gram=source@source[a].T/source.shape[1];lam=max(gram[a].trace()/len(a),1.e-8)
        scores=[]
        for pen in penalties:
            pred=base[b]+gram[b]@np.linalg.solve(gram[a]+pen*lam*np.eye(len(a)),center_menu(target[a]))
            scores.append(((center_menu(pred)-center_menu(yy[b]))**2).mean())
        errors.append(scores)
    pen=penalties[np.argmin(np.mean(errors,axis=0))] if errors else 1.
    return direct(x,y,stage,tr,te,pen),pen


def compare(x,m,rep,ids,stage,tr,te):
    y=np.nanmean(rep,axis=2)
    out={}
    banks={}
    nxt=te.reshape(-1,2)[:,::-1].ravel()
    baseline=ShiftBank(x[tr],m[tr],y[tr],rep[tr],ids[tr],stage[tr],"joint")
    cols=baseline.cols
    for variant in ("joint","rna","utility","uniform","shuffled_middle"):
        mid=m[tr]
        if variant=="shuffled_middle":
            p=np.arange(len(tr))
            for s in np.unique(stage[tr]):
                ix=np.flatnonzero(stage[tr]==s)
                p[ix]=np.roll(ix,1)
            mid=x[tr]+(mid-x[tr])[p]
        bank=baseline if variant=="joint" else ShiftBank(x[tr],mid,y[tr],rep[tr],ids[tr],stage[tr],
                                                         "joint" if variant=="shuffled_middle" else variant)
        banks[variant]=bank
        w=bank.step(x[te],stage[te])
        out[variant]=bank.read(w,stage[te])
        if variant=="utility":
            out["direct_metric"]=bank.read(w,stage[te],bank.resid)
        if variant=="joint":
            out["raw_atom_readout"]=bank.read(w,stage[te],bank.resid)
            out["skip"]=np.stack([bank.utility[s] for s in stage[te]])
            out["swap"]=bank.read(bank.step(x[nxt],stage[nxt]),stage[te])
            shift_test=(m[te]-x[te])[:,cols]/bank.scale-np.stack([bank.means[s][1] for s in stage[te]])
            centered_restart=kernel(bank.d,shift_test)@bank.read_weights
            out["restart"]=out["skip"]+centered_restart-np.stack([bank.readouts[bank.stage==s].mean(0) for s in stage[te]])
            out["rna_error_own"]=np.sqrt(np.mean((bank.displacement(w,stage[te])-(m[te]-x[te])[:,cols]/bank.scale)**2,1))
            out["rna_error_skip"]=np.sqrt((shift_test**2).mean(1))
    out["direct_full"]=direct(x,y,stage,tr,te)
    out["direct_kernel"]=direct(x,y,stage,tr,te,nonlinear=True)
    out["direct_tuned"],pen=tuned_direct(x,y,ids,stage,tr,te)
    out["direct_panel"]=direct(x[:,cols],y,stage,tr,te)
    v=baseline.initial(x[te],stage[te])
    estimated=ridge(baseline.origin,baseline.d,v)
    out["linear_chain"]=out["skip"]+ridge(baseline.d,baseline.resid,estimated)
    return out,banks,pen


def pair_boot(loss,base,idx,stage,seed=427):
    names=np.unique(idx)
    # Resampling whole paired lineages jointly gives shared pair observations
    # multiplicities n_i*n_j; reject bootstrap draws with no supported pair.
    g,h=idx[::2],idx[1::2]
    rng=np.random.default_rng(seed)
    count=rng.multinomial(len(names),np.full(len(names),1/len(names)),size=2000)
    def weighted(weights,score):
        sums=np.zeros(len(weights));den=np.zeros(len(weights))
        for a,group in enumerate(names):
            totals=np.zeros(len(weights));ns=np.zeros(len(weights))
            for s in np.unique(stage):
                use=(stage[::2]==s)&((g==group)|(h==group))
                if not use.any():
                    continue
                n=weights[:,np.searchsorted(names,g[use])]*weights[:,np.searchsorted(names,h[use])]
                good=n.sum(1)>0
                totals[good]+=(n@score[use])[good]/n.sum(1)[good]
                ns[good]+=1
            good=(ns>0)&(weights[:,a]>0)
            sums[good]+=weights[good,a]*totals[good]/ns[good]
            den[good]+=weights[good,a]
        return np.sqrt(sums[den>0]/den[den>0])
    diff=weighted(count,loss)-weighted(count,base)
    singleton=np.ones((len(names),len(names)))-np.eye(len(names))
    leave=weighted(singleton,loss)-weighted(singleton,base)
    return dict(ci=np.quantile(diff,[.025,.975]).tolist(),leave_one_range=[float(leave.min()),float(leave.max())],
                effective_draws=len(diff))


def evaluate(tag,ids,stage,x,m,rep,acts,out,audit):
    ids=ids.astype(str);stage=stage.astype(str)
    y=np.nanmean(rep,axis=2)
    rows=[];preds={};freeze=[];leak=0.
    for f,(a,b) in enumerate(combinations(np.unique(ids),2)):
        tr=np.flatnonzero((ids!=a)&(ids!=b))
        test=[]
        for s in np.unique(stage[tr]):
            left=np.flatnonzero((ids==a)&(stage==s));right=np.flatnonzero((ids==b)&(stage==s))
            if len(left)==len(right)==1:
                test.extend([left[0],right[0]])
        if not test:
            continue
        te=np.array(test)
        result,banks,pen=compare(x,m,rep,ids,stage,tr,te)
        if audit:
            altered_m=m.copy(); altered_rep=rep.copy()
            blind=np.flatnonzero((ids==a)|(ids==b))
            altered_m[blind]=17.;altered_rep[blind]=37.
            alt,_,_=compare(x,altered_m,altered_rep,ids,stage,tr,te)
            for key in result:
                if key not in ("restart","rna_error_own","rna_error_skip"):
                    leak=max(leak,float(np.abs(result[key]-alt[key]).max()))
        with (out/f"{tag}-{f}.pkl").open("wb") as stream:
            pickle.dump((banks,tr,te),stream)
        freeze.append([f,float(pen),banks["joint"].min_tech])
        rows.extend(test)
        for k,v in result.items():
            preds.setdefault(k,[]).append(v)
    rows=np.array(rows); partner=rows.reshape(-1,2)[:,::-1].ravel()
    predictors={k:np.concatenate(v) for k,v in preds.items()}
    np.savez_compressed(out/f"{tag}.npz",row=rows,truth=y[rows],ids=ids[rows],stage=stage[rows],**predictors)
    assert leak==0
    metrics={};lines={};mse={}
    for k,p in predictors.items():
        if k.startswith("rna_error"):
            metrics[k]=float(np.mean([p[ids[rows]==g].mean() for g in np.unique(ids)]));continue
        metrics[k],lines[k]=assess(p,y[rows],rep[rows],ids[rows],stage[rows],rows,partner)
        e=center_menu(p-y[rows]);mse[k]=np.mean((e[::2]-e[1::2])**2,axis=1)*2*e.shape[1]/(e.shape[1]-1)
    delta={k:pair_boot(mse["joint"],val,ids[rows],stage[rows]) for k,val in mse.items() if k!="joint"}
    return dict(n_lineages=len(np.unique(ids)),n_menu_rows=len(set(rows)),n_action=len(acts),
                metrics=metrics,by_lineage=lines,fold_choice_and_min_paired_assays=freeze,pair_uncertainty=delta,
                train_blind_poison_shift=leak if audit else None)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path);parser.add_argument("--audit",action="store_true");args=parser.parse_args()
    args.out=args.out.resolve();args.out.mkdir(exist_ok=True)
    data=list(panels())
    import data as am
    wd=Path.cwd();os.chdir(am.BASE/"lcw_stage2_amplitude50_20261204")
    try:
        _,v=am.ewing()
    finally:
        os.chdir(wd)
    data.append(("A673_later",v.ids,v.context,v.start,v.middle,v.all_doses[:,3],v.acts))
    scores={}
    for tag,*fields in data:
        scores[tag]=evaluate(tag,*fields,args.out,args.audit)
        print(tag,{m:round(scores[tag]["metrics"][m]["interaction_rmse"],6)
                   for m in ("joint","skip","swap","direct_tuned","linear_chain","restart")},flush=True)
    (args.out/"scores.json").write_text(json.dumps(scores,indent=2,allow_nan=False))
