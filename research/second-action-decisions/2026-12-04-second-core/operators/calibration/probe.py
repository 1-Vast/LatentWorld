"""Transfer a predetermined balanced-mixture reverse-order pair to held cultures."""
import json
import os
from pathlib import Path
import sys
import numpy as np

SRC=Path(os.environ.get('EMOND_ROOT','/root/autodl-tmp/lcw_temporal_lineage.TiIUlxdk/drug/ecology'))
sys.path.insert(0,str(SRC))
from audit import load_raw
from composition import CALIBRATION,schedules
from order_calibration import terminal

EXCLUDE={'MCF7_DoxoR':set(range(8,14)),'MCF7_PacliR':set(),'T47D_PacliR':set(range(8,14))}


def panel(line):
    r=load_raw(SRC/'authors/Validation/_Excel'/(line+'_master_fluorescence_results.xlsx'))[:,1:4]
    slopes,offsets=map(np.array,CALIBRATION[line])
    n=10.**offsets[None,None,None,:,None]*r[:,:,:,1:,:]**slopes[None,None,None,:,None]
    ok=(r>0).all(axis=3)
    g=np.full((26,3,2),np.nan)
    total=np.full((26,3),np.nan)
    spans={}
    for i in range(26):
        if i in EXCLUDE[line]: continue
        for m in range(3):
            use=ok[i,m,:,0]&ok[i,m,:,-1]
            if use.sum()<2:continue
            a=n[i,m][use,:,0]
            b=n[i,m][use,:,-1]
            g[i,m]=np.log(b.sum(0)/a.sum(0))
            total[i,m]=np.log(b.sum()/a.sum())
            spans[i,m]=np.log(b.sum(1)/a.sum(1))
    fixed=n[:8]
    fixed=np.where(ok[:8,:,:,None,:],fixed,np.nan)
    means=np.nanmean(fixed,axis=2)
    ini=np.nanmean(means[:,:,:,0],axis=0)
    p0=ini/ini.sum(1,keepdims=True)
    lg=np.log(means[:,:,:,::2]/means[:,:,:,0:1]).transpose(3,0,1,2)
    c=np.stack([terminal(lg,path,False) for path in schedules()])
    return dict(g=g,total=total,p=p0,c=c,spans=spans)


def score_rows(rec):
    if not rec:return {}
    truth=np.array([r['observed'] for r in rec])
    metrics={}
    for k in rec[0]['pred']:
        est=np.array([r['pred'][k] for r in rec])
        pos=.5+.5*np.sign(np.where(abs(est)<1e-12,0,est))
        hit=np.where(truth>0,pos,np.where(truth<0,1-pos,1))
        metrics[k]=dict(rmse=float(np.mean((est-truth)**2)**.5),accuracy=float(hit.mean()),
                        regret=float(np.mean((1-hit)*abs(truth))))
    groups={}
    for r in rec:
        ident=tuple(r['source']+r['target'][:-1])
        groups.setdefault(ident,[]).append(r)
    flips=[v for v in groups.values() if len(v)==2 and v[0]['observed']*v[1]['observed']<0]
    strict_flips={k:sum(all(r['observed']*r['pred'][k]>1e-12 for r in pair) for pair in flips)
                  for k in rec[0]['pred']}
    stable=sum(all(r['separated'] for r in pair) for pair in flips)
    return dict(n=len(rec),unique_targets=len({tuple(r['target']) for r in rec}),panels=len(groups),
                opposite_target_pairs=len(flips),opposite_both_separated=stable,strict_correct=strict_flips,
                separated=sum(bool(x['separated']) for x in rec),metrics=metrics)


def compare(p,arms):
    return float(np.diff(np.log(np.exp(arms)@p))[0]*-1)


def run():
    panels={name:panel(name) for name in CALIBRATION}
    result=[]
    for s,cal in panels.items():
        for layout,start in [('14+14',8),('weekly',20)]:
            for dose in range(3):
                i=start+dose
                if i in EXCLUDE[s]:continue
                pair=[i,i+3]
                obs=cal['g'][pair,1]
                dg=cal['total'][i,1]-cal['total'][i+3,1]
                cc=cal['c'][pair,1]
                source_pred=compare(cal['p'][1],cc)
                cd=cc[0]-cc[1]
                target=obs[0]-obs[1]
                rho=np.clip((target@cd)/(cd@cd),-1,1) if cd@cd>1e-14 else 0.
                for t,test in panels.items():
                    for layout2,start2 in [('14+14',8),('weekly',20)]:
                        for d2 in range(3):
                            j=start2+d2
                            if j in EXCLUDE[t]:continue
                            if s==t and layout==layout2 and dose==d2:kind='ratio'
                            elif s==t and layout==layout2 and dose==1 and d2!=1:kind='dose'
                            elif s==t and layout!=layout2 and dose==d2:kind='layout'
                            elif s!=t and layout==layout2 and dose==d2:
                                if s.split('_')[1]==t.split('_')[1]:kind='cross_same_drug'
                                elif s.split('_')[0]==t.split('_')[0]:kind='cross_parent_new_drug'
                                else:kind='cross_new_parent_and_drug'
                            else:continue
                            for m in [0,2]:
                                p=test['p'][m]
                                tc=test['c'][[j,j+3],m]
                                ct=compare(p,tc)
                                methods=dict(zero=0.,carry=float(dg),subgroup=compare(p,obs),
                                    swap_subgroup=compare(p[::-1],obs),clock=ct,
                                    scalar_clock=ct+dg-source_pred,
                                    calibrate_subgroup_clock=compare(p,tc+obs-cc),
                                    calibrate_clock_direction=compare(p,(tc+tc[::-1])/2+rho*(tc-tc[::-1])/2))
                                truth=test['total'][j,m]-test['total'][j+3,m]
                                if not np.isfinite([truth,*methods.values()]).all():continue
                                diff=test['spans'][j,m][:,None]-test['spans'][j+3,m][None,:]
                                result.append(dict(kind=kind,source=[s,layout,dose+1],target=[t,layout2,d2+1,(1+m)*.25],
                                                   observed=float(truth),pred=methods,separated=bool(np.all(diff>0) or np.all(diff<0))))
    scores={kind:{line:score_rows([r for r in result if r['kind']==kind and (line=='all' or r['target'][0]==line)])
                  for line in ['all',*panels]} for kind in sorted({r['kind'] for r in result})}
    Path('predictions.json').write_text(json.dumps(result,allow_nan=False))
    Path('scores.json').write_text(json.dumps(scores,allow_nan=False,indent=2))
    for kind,p in scores.items():
        q=p['all']
        print(kind,q['n'],q['opposite_target_pairs'],q['strict_correct'],[(k,round(v['regret'],4)) for k,v in q['metrics'].items()])


if __name__=='__main__':
    run()
