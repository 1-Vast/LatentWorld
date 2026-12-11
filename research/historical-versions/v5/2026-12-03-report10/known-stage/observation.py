"""Cross-fitted measurement correction and marginal predictive coverage at 48 hours."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from score_known import components, interval


def weight(groups):
    _, inv, count=np.unique(groups,return_inverse=True,return_counts=True)
    return 1 / (len(count)*count[inv])


def regress(x, y, index, at, groups):
    w=weight(groups[index])
    xm, ym=w@x[index], w@y[index]
    xc=x[index]-xm
    cov=(xc.T*w)@xc
    coef=np.linalg.solve(cov+4*np.trace(cov)/x.shape[-1]*np.eye(x.shape[-1]),
                         (xc.T*w)@(y[index]-ym))
    return ym+(x[at]-xm)@coef


def score(y, mu, sd):
    z=(y-mu)/sd
    crps=sd*(z*(2*ndtr(z)-1)+2*np.exp(-z*z/2)/np.sqrt(2*np.pi)-1/np.sqrt(np.pi))
    return dict(mse=float(np.mean((y-mu)**2)),crps=float(crps.mean()),
                cover80=float(np.mean(abs(z)<=1.2815515655446004)),
                width80=float(np.mean(2*1.2815515655446004*sd)))


def main():
    p=argparse.ArgumentParser()
    for opt in ("previous","panel","features","out"):
        p.add_argument("--"+opt,type=Path,required=True)
    args=p.parse_args()
    sys.path.insert(0,str(args.previous))
    from experiment import load_panel,features,split
    panel=load_panel(args.panel,True)
    means,raw=features(panel,np.ones(len(panel["ids"]),bool),args.features)[:2]
    groups,donors=panel["unit"].astype(str),panel["donor"].astype(str)
    records,arrays,donor_sets=[],{},{}
    for group,tr,dev,te in split(panel):
        for stage in (0,1):
            eligible=panel["eligible"][:,stage]
            train,test=tr&eligible,te&eligible
            if not test.any():
                continue
            x=means[:,stage]
            both=np.concatenate((means[:,stage+1],means[:,stage+2]),axis=1)
            mid=raw[:,stage+1]
            oof=np.empty((len(x),128))
            for culture in np.unique(groups[train]):
                held=train&(groups==culture)
                inside=train&~held&~np.isin(donors,donors[held])
                if not inside.any():
                    raise ValueError("Cross-fit needs another independent training culture")
                oof[held]=regress(x,both,inside,held,groups)
            w=weight(groups[train])
            e=mid[train]-oof[train,None,:64]
            v=both[train,None,64:]-oof[train,None,64:]
            slope=float((np.mean(e*v,axis=(1,2))@w)/(np.mean(e*e,axis=(1,2))@w))
            gain=float(np.clip(slope,0,1))
            fit=regress(x,both,train,test,groups)
            pri=fit[:,None,64:]
            obs=mid[test]-fit[:,None,:64]
            result=pri+gain*obs
            y=both[test,None,64:]
            scales={}
            for name,err in (("open",v),("measured",v-gain*e)):
                var=w@np.mean(err**2,axis=1)
                scales[name]=np.sqrt((var+var.mean())/2)
            baseline=score(y,pri,scales["open"])
            measured=score(y,result,scales["measured"])
            ids=panel["plate_ids"][test,stage:stage+2].astype(str)
            layout=np.sort(ids,axis=2).reshape(len(ids),4)
            lookup={}
            for i,identity in enumerate(layout):
                lookup.setdefault(tuple(identity),[]).append(i)
            units=[]
            for idx in lookup.values():
                for i in idx:
                    other=[j for j in idx if i!=j]
                    if not other:
                        continue
                    wrong=pri[i]+gain*(mid[test][other]-fit[i,None,:64])
                    units.append(float(((wrong-y[i])**2).mean()-((result[i]-y[i])**2).mean()))
            key=f"{group}_{stage}__"
            for name,value in dict(y=y,open=pri,measured=result,open_sd=scales["open"],
                                   measured_sd=scales["measured"],mid_obs=mid[test],mid_fit=fit[:,:64],
                                   layout=layout,ids=panel["ids"][test],donors=donors[test],gain=gain).items():
                arrays[key+name]=value
            donor_sets.setdefault(group,set()).update(donors[test])
            record=dict(culture=group,start_h=24*stage,n=int(test.sum()),n_matched=len(units),gain=gain,
                        raw_gain=slope,swap_gain=float(np.mean(units)) if units else None)
            for name in baseline:
                record["open_"+name],record["measured_"+name]=baseline[name],measured[name]
                record["difference_"+name]=measured[name]-baseline[name]
            records.append(record)
    np.savez_compressed(args.out/"observation-predictions.npz",**arrays)
    parts=components(donor_sets)
    summary={str(h):{k:interval([r for r in records if r["start_h"]==h],parts,k)
                     for k in ("open_mse","measured_mse","difference_mse","swap_gain","open_crps",
                               "measured_crps","difference_crps","open_cover80","measured_cover80",
                               "open_width80","measured_width80")} for h in (0,24)}
    (args.out/"observation.json").write_text(json.dumps(dict(rows=records,summary=summary,components=parts),
                                                       indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({h:{k:round(v["mean"],6) for k,v in rows.items()} for h,rows in summary.items()}))


if __name__=="__main__":
    main()
