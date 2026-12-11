"""Recalculate the order contrast from physical source wells without model fits."""
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import openpyxl
import probe


def source(line):
    p=probe.SRC/'authors/Validation/_Excel'/(line+'_master_fluorescence_results.xlsx')
    rows=list(openpyxl.load_workbook(p,read_only=True,data_only=True).worksheets[0].values)
    area,s,r=[np.array([row[1:391] for row in rows[i:i+9]],float).T.reshape(26,5,3,9)[:,1:4] for i in [5,19,34]]
    slope,offset=probe.CALIBRATION[line]
    ns, nr=s**slope[0]*10**offset[0],r**slope[1]*10**offset[1]
    valid=(area>0)&(s>0)&(r>0)
    init=[]
    for mix in range(3):
        means=np.array([[np.mean(x[i,mix,:,0][valid[i,mix,:,0]]) for x in [ns,nr]] for i in range(8)]).mean(0)
        init.append(means/means.sum())
    return ns,nr,area,valid,np.array(init),hashlib.sha256(p.read_bytes()).hexdigest()


def outcomes(d,i,m):
    ns,nr,ar,valid,_,_=d
    ok=valid[i,m,:,0]&valid[i,m,:,-1]
    first=np.column_stack([ns[i,m,ok,0],nr[i,m,ok,0]])
    last=np.column_stack([ns[i,m,ok,-1],nr[i,m,ok,-1]])
    group=last.sum(0)/first.sum(0)
    return (group,np.log(last.sum()/first.sum()),last/first,
            np.log(ar[i,m,ok,-1].sum()/ar[i,m,ok,0].sum()))


def rate(y,d):
    return float(.5 if d==0 else np.sign(y)==np.sign(d))


def main():
    raw={k:source(k) for k in probe.CALIBRATION}
    rows=json.loads(Path('predictions.json').read_text())
    check=[]; flips={}; physical=[]; area=[]; details=[]
    def index(x):
        return (8 if x[1]=='14+14' else 20)+x[2]-1
    for row in rows:
        s,t=row['source'],row['target']
        i,j=index(s),index(t)
        m=0 if t[3]==.25 else 2
        a,b=[outcomes(raw[s[0]],k,1) for k in [i,i+3]]
        x,y=[outcomes(raw[t[0]],k,m) for k in [j,j+3]]
        p=raw[t[0]][4][m]
        z=np.log((a[0]@p)/(b[0]@p))
        h=x[1]-y[1]; direct=a[1]-b[1]
        check += [z-row['pred']['subgroup'],h-row['observed'],direct-row['pred']['carry']]
        if row['kind']!='ratio': continue
        swap=raw[t[0]][4][2-m]
        wrong=np.log((a[0]@swap)/(b[0]@swap))
        v=[np.log((va@p)/(vb@p)) for va,vb in itertools.product(a[2],b[2])]
        physical.append(dict(source=s,ratio=t[3],n=len(v),consistent=sum(rate(h,zz) for zz in v),
                             wrong_fraction_hit=rate(h,wrong),wrong_fraction_cost=abs(h)*(1-rate(h,wrong))))
        ya=x[3]-y[3]
        area.append(dict(source=s,ratio=t[3],delta=ya,
                    subgroup_correct=rate(ya,z),carry_correct=rate(ya,direct),
                    subgroup_regret=abs(ya)*(1-rate(ya,z)),carry_regret=abs(ya)*(1-rate(ya,direct))))
        flips.setdefault(tuple(s),[]).append(row)
    for key,pair in flips.items():
        if pair[0]['observed']*pair[1]['observed']<0:
            details.append(dict(probe=key,separated=all(r['separated'] for r in pair),
              observed=[r['observed'] for r in pair],subgroup=[r['pred']['subgroup'] for r in pair],
              carry=[r['pred']['carry'] for r in pair],
              both_correct=all(r['pred']['subgroup']*r['observed']>0 for r in pair)))
    assert max(abs(np.array(check)))<1e-9
    hashes={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in ['predictions.json','scores.json']}
    subprocess.run([sys.executable,'probe.py'],stdout=subprocess.DEVNULL,check=True)
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==v for p,v in hashes.items())
    summary=dict(single_well_pair_allocation_hits=sum(v['consistent'] for v in physical),
            single_well_pair_allocation_total=sum(v['n'] for v in physical),
            robust_to_every_probe_well_pair=sum(v['consistent']==v['n'] for v in physical),
            actual_wrong_fraction_accuracy=np.mean([v['wrong_fraction_hit'] for v in physical]),
            actual_wrong_fraction_cost=np.mean([v['wrong_fraction_cost'] for v in physical]),
            area_subgroup_accuracy=np.mean([r['subgroup_correct'] for r in area]),
            area_carry_accuracy=np.mean([r['carry_correct'] for r in area]),
            area_subgroup_cost=np.mean([r['subgroup_regret'] for r in area]),
            area_carry_cost=np.mean([r['carry_regret'] for r in area]))
    Path('verification.json').write_text(json.dumps(dict(n=len(check),max_error=float(max(abs(np.array(check)))),
         source_sha256={k:d[-1] for k,d in raw.items()},prediction_sha256=hashes,summary=summary,
         opposite_fraction_cases=details,well_sensitivity=physical,area_crosscheck=area),indent=2))


if __name__=='__main__':
    main()
