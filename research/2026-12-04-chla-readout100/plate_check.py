"""Independent extraction and baseline audit for the supplementary cross-plate analyses."""
import json,itertools
from pathlib import Path
import numpy as np
from pdo import extract,read,IDS,DRUGS
from direction import dump
from cross_plate import load
from audit_run import macro
def run():
    d,v,matched,tab=load();summ={}
    for label in ['Busch_primary_to_follow','Busch_follow_to_primary']:
        z=np.load('out/'+label+'.npz');res=next(p for p in json.load(open('cross_plate.json')) if p['source_to_target']==label)
        nstrict={k:0 for k in res['scores']};err=0;rep=0;fs=0;confirmed=0
        for k in range(0,len(z['y']),2):
            ix=[k,k+1];ix0=z['i'][ix]
            a=tab.loc[d.ids[ix0]].to_numpy();h=v.repy[ix0]
            if a[0].argmax()!=a[1].argmax():
                fs+=1;confirmed+=int(np.all(h.argmax(1)==a.argmax(1)[:,None]))
            for lo,hi in itertools.combinations(range(len(d.acts)),2):
                initial=np.sign(a[:,lo]-a[:,hi]);ends=np.sign(h[:,lo]-h[:,hi])
                if initial.prod()!=-1 or not (ends==initial[:,None]).all():continue
                rep+=1
                for nm in nstrict:
                    p=z[nm][ix];nstrict[nm]+=int(np.array_equal(np.sign(p[:,lo]-p[:,hi]),initial))
        assert rep==35 and nstrict==res['strict']
        for key,score in res['scores'].items():
            err=max(err,abs(score-macro(z['y'],z[key],d.ids[z['i']],d.stage[z['i']])))
        assert err<1e-10
        summ[label]=dict(replicated_pair_signs=rep,menu_flip_candidates=fs,menu_flips_confirmed=confirmed,score_max_error=float(err))
    black={};extract(black);pd,rr,_,_=read();z=np.load('out/PDO.npz');ix=z['i']
    y=-np.array([[black[g,t,a] for a in DRUGS] for g,t in zip(pd.ids,pd.stage)])
    summ['PDO_published_mean_sensitivity']={k:macro(y[ix],z[k],pd.ids[ix],pd.stage[ix]) for k in ['own','swapped','common','direct_full','measured_direct']}
    summ['PDO_largest_difference']=float(np.max(abs(pd.y-y)))
    dump('plate_check.json',summ)
if __name__=='__main__':run()

