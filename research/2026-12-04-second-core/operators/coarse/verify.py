"""Read source wells separately and recompute mass, held-out scores and overlaps."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import openpyxl

import coarse


def main():
    records=json.loads(Path('predictions.json').read_text())
    scores=json.loads(Path('scores.json').read_text())
    fingerprints={}
    audit={}
    all_errors=[]
    for line in coarse.CALIBRATION:
        path=coarse.SRC/'authors/Validation/_Excel'/(line+'_master_fluorescence_results.xlsx')
        rows=list(openpyxl.load_workbook(path,read_only=True,data_only=True).worksheets[0].values)
        source=np.stack([np.array([r[1:391] for r in rows[b:b+9]],float).T.reshape(26,5,3,9) for b in (5,19,34)],-2)
        slopes,offsets=map(np.array,coarse.CALIBRATION[line])
        n=np.zeros((26,5,3,9,2))
        for k in range(2):
            n[:,:,:,:,k]=10**offsets[k]*source[:,:,:,k+1,:]**slopes[k]
        trace={}
        for cond in range(26):
            for mix in range(5):
                channels=(0,1) if mix==0 else (0,2) if mix==4 else (0,1,2)
                for rep in range(3):
                    v=source[cond,mix,rep][list(channels)]
                    if (v>0).all():
                        trace.setdefault((mix,tuple(v.ravel())),[]).append(cond+1)
        fingerprints[line]=trace
        known=[r for r in records[line+'.known_schedule'] if r['day']==28]
        baseline_fractions=[]
        for row in known:
            i=row['cond']-1
            gr=[]
            for k,m in [(0,0),(1,4)]:
                good=(source[i,m][:,[0,k+1]][:,:,[0,8]]>0).all(axis=(1,2))
                gr.append(n[i,m,good,8,k].sum()/n[i,m,good,0,k].sum())
            m=int(row['ratio']*4)
            good_start=(source[i,m,:,:,0]>0).all(axis=1)
            initial=n[i,m,good_start,0].sum(0)
            base=initial/initial.sum()
            count=base*np.array(gr)
            all_errors+= [row['pred']['pure_mass'][0]-np.log(count.sum()),row['pred']['pure_mass'][1]-count[1]/count.sum()]
            valid=(source[i,m][:,:,[0,8]]>0).all(axis=(1,2))
            end=n[i,m,valid,8].sum(0); first=n[i,m,valid,0].sum(0)
            all_errors+=[row['y'][0]-np.log(end.sum()/first.sum()),row['y'][1]-end[1]/end.sum()]
            # Other continuous pure treatments provide an action-agnostic differential-growth benchmark.
            pooled=[]
            for other in range(8):
                if i==other:continue
                differential=[]
                for cl,im in [(0,0),(1,4)]:
                    ok=(source[other,im][:,[0,cl+1]][:,:,[0,8]]>0).all(axis=(1,2))
                    if ok.sum()>=2:differential.append(np.log(n[other,im,ok,8,cl].sum()/n[other,im,ok,0,cl].sum()))
                if len(differential)==2:pooled.append(differential[1]-differential[0])
            if pooled:
                odds=initial[1]/initial[0]*np.exp(np.mean(pooled))
                baseline_fractions.append([i,(odds/(1+odds)-row['y'][1])**2])
        grouped={}
        for cond,value in baseline_fractions:grouped.setdefault(cond,[]).append(value)
        for task in ['known_schedule','new_schedule']:
            subset=[r for r in records[line+'.'+task] if r['day']==28]
            for label,q in scores[line][task]['day28']['metrics'].items():
                ms=[]
                for cond in sorted({r['cond'] for r in subset}):
                    es=np.array([np.subtract(r['pred'][label],r['y'])**2 for r in subset if r['cond']==cond])
                    ms.append(es.mean(0))
                x=np.sqrt(np.array(ms).mean(0))
                all_errors+=list(x-[q['log_growth'],q['fraction']])
        # Exact re-estimation after all outcome observations in new schedules are overwritten.
        panel=coarse.load(line)
        fit=coarse.strong_data(panel,1)
        panel['y'][8:]+=0.25
        again=coarse.strong_data(panel,1)
        assert all(np.array_equal(x,y) for x,y in zip(fit,again))
        audit[line]=dict(source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                         pure_recomputed_menus=len(known),zero_change_of_training_after_relabel=True,
                         action_agnostic_pure_fraction_rmse=float(np.sqrt(np.mean
                                 ([np.mean(q) for q in grouped.values()]))))
    overlaps={}
    for i,a in enumerate(fingerprints):
        for b in list(fingerprints)[i+1:]:
            pairs=sorted({(c,d) for k in fingerprints[a].keys()&fingerprints[b].keys()
                          for c in fingerprints[a][k] for d in fingerprints[b][k]})
            unexcluded=[v for v in pairs if v[0]-1 not in coarse.EXCLUDE[a] and v[1]-1 not in coarse.EXCLUDE[b]]
            overlaps[a+'/'+b]={'identical_condition_pairs':pairs,'retained':unexcluded}
    assert max(abs(np.array(all_errors)))<1e-10
    assert not any(q['retained'] for q in overlaps.values())
    replay={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in ['scores.json','predictions.json']}
    subprocess.run([sys.executable,'coarse.py'],check=True,stdout=subprocess.DEVNULL)
    for p,h in replay.items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
    Path('verification.json').write_text(json.dumps(dict(sources=audit,checked=len(all_errors),
        max_error=float(max(abs(np.array(all_errors)))),exact_replay_sha256=replay,
        complete_trace_overlaps=overlaps),indent=2))


if __name__=='__main__':
    main()
