"""Exact fixed-budget panel and identity attribution for the after-the-fact SVD positive."""
import itertools
import json
from pathlib import Path

import numpy as np

import pdxo
from run import LAM,eligible,loss,make_base,menu,readouts,split_inner,swap_row

d=pdxo.load(None);z=np.load('locked/pdxo-decision.npz'); sets=np.array(list(itertools.combinations(range(12),4)));out={}; records=[]
for j,(alltr,te) in enumerate(d['folds']):
    fit,dev=split_inner(alltr,d['ids']);p,q=menu(d,fit);fit,dev,tr,te=[eligible(d,i,p,q) for i in [fit,dev,alltr,te]];h=str(j)+'/';y=d['y'];act=np.r_[p,q];bv=make_base(d,fit,dev,act);bt=make_base(d,tr,te,act)
    candidates=[];selected=np.flatnonzero(np.all(np.sort(p[sets],axis=1)==np.sort(z[h+'probes']),axis=1))[0]; own=None;alt=None
    for i,sel in enumerate(sets):
        v=[loss(readouts(bv,y[fit][:,p],y[dev][:,p],sel,'svd',l),y[dev][:,q]).mean(0) for l in LAM];lam=LAM[min(range(len(LAM)),key=lambda n:(v[n][0],v[n][4]))]
        pred=readouts(bt,y[tr][:,p],y[te][:,p],sel,'svd',lam);candidates.append(loss(pred,y[te][:,q])[:,:4]);
        if i==selected:
            assert np.allclose(pred,z[h+'svd'],rtol=0,atol=1e-12);own=candidates[-1]; who=swap_row(d['ids'][te],d['stage'][te]);alt=loss(readouts(bt,y[tr][:,p],y[te[who]][:,p],sel,'svd',lam),y[te][:,q])[:,:4]
    c=np.stack(candidates);common=loss(bt['b'][:,12:],y[te][:,q])[:,:4];random=c.mean(0);out[h+'frozen']=own;out[h+'other']=alt;out[h+'random_mean']=random;out[h+'common']=common;out[h+'all_regrets']=c[:,:,0];records.append(np.stack([own,alt,random,common]))
xx=np.concatenate(records,axis=1);dif=xx[0,:,0]-xx[2,:,0];dc=xx[0,:,0]-xx[3,:,0];boot=np.random.default_rng(106).integers(len(dif),size=(4000,len(dif)))
summary=dict(methods=['frozen','wrong_patient','mean_all_495','common'],metrics=['regret','top3_regret','top1_hit','top3_hit'],mean=xx.mean(1).tolist(),wins_over_common=int((dc<-1e-10).sum()),losses_to_common=int((dc>1e-10).sum()),wins_over_random_expectation=int((dif<-1e-10).sum()),interval_delta_vs_expected_random=np.quantile(dif[boot].mean(1),[.025,.975]).tolist(),interval_delta_vs_common=np.quantile(dc[boot].mean(1),[.025,.975]).tolist())
np.savez_compressed('pdxo-svd-all.npz',**out);Path('pdxo-svd-audit.json').write_text(json.dumps(summary,indent=2));print(summary)
