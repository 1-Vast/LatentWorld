"""Audit original fluorescence, action labels, temporal masks, and selector use."""
from pathlib import Path
from itertools import combinations
import hashlib
import json
import subprocess
import sys

import numpy as np
import openpyxl

import decision as d


def rawdata():
    result={}
    for line in d.CALIBRATION:
        path=d.SRC/'authors/Validation/_Excel'/(line+'_master_fluorescence_results.xlsx')
        w=openpyxl.load_workbook(path,read_only=True,data_only=True)
        vals=list(w.worksheets[0].iter_rows(max_row=43,max_col=391,values_only=True))
        assert [a[0] for a in vals[5:14]]==['D'+str(i) for i in [0,4,7,11,14,18,21,25,28]]
        # Each physical well is a column. Block labels identify drug roles and dose band.
        labels=[str(vals[2][1+i*15]).lower() for i in range(26)]
        for idx in range(3):
            dose=['low','med','high'][idx]
            assert all(dose in labels[i+idx] for i in [5,14,17])
            assert 'combo' in labels[5+idx] and 'constant dis' in labels[17+idx]
            assert 'constant' in labels[14+idx] and 'constant dis' not in labels[14+idx]
        if line=='MCF7_DoxoR':
            p=list(w.worksheets[1].iter_rows(min_row=4,max_row=29,max_col=11,values_only=True))
            encoded=[[(r[j+2],r[j+7]) for j in range(4)] for r in p]
            assert np.array_equal([[ [z[0] for z in encoded[:8]].index(v) for v in row] for row in encoded],
                                  d.schedules())
        slopes,offsets=d.CALIBRATION[line]
        def field(row):
            return np.array([r[1:] for r in vals[row:row+9]],float).reshape(9,26,5,3)[:,:,1:4].transpose(1,2,3,0)
        area,s,r=[field(j) for j in [5,19,34]]
        ns=10.**offsets[0]*s**slopes[0];nr=10.**offsets[1]*r**slopes[1]
        result[line]=dict(n=ns+nr,area=area,sha=hashlib.sha256(path.read_bytes()).hexdigest())
    return result


def main():
    data=rawdata()
    rec=json.loads(Path('predictions.json').read_text())
    rows=d.extract()
    errors=[];perturbed=[];closed=[];change={}
    keys=sorted({r['key'] for r in rows})
    for key in keys:
        altered=[]
        for r in rows:
            item=r.copy()
            if r['key']==key and r['y'] is not None:
                item['growth']=r['growth']+np.arange(6).reshape(3,2)*8
                item['y']=r['y']+np.array([-7.,12.,9.])
            altered.append(item)
        pred,_=d.run(altered,only=key)
        def lookup(r):return r['scope'],r['line'],r['dose'],r['mix'],r['sentinel']
        orig={lookup(r):r for r in rec if (r['line'],r['dose'])==key}
        for p in pred:
            old=orig[lookup(p)]
            for m,v in p['pred'].items():perturbed.extend(np.asarray(v)-old['pred'][m])
        for r in altered:
            if r['key']==key:r['a1']=r['a1']*np.array([3.,.2])
        pred,_=d.run(altered,only=key)
        for p in pred:
            old=orig[lookup(p)]
            for m,v in p['pred'].items():
                if 'predicted' in m or 'skip' in m or m in ['common','start_direct']:
                    closed.extend(np.asarray(v)-old['pred'][m])
    for scope in ['other_doses','other_systems']:
        summary={}
        rr=[r for r in rec if r['scope']==scope]
        for line in ['all',*data]:
            subset=[r for r in rr if line=='all' or r['line']==line]
            changes={}
            for a,b in [('sub_observed','common'),('sub_observed','sub_observed_swap_ratio'),
                        ('sub_predicted','sub_skip'),('sub_predicted','sub_predicted_swap_ratio')]:
                choices=[(np.argmin(r['pred'][a]),np.argmin(r['pred'][b]),np.argmin(r['y'])) for r in subset]
                changes[a+'/'+b]=dict(changed=sum(x!=y for x,y,_ in choices),corrected=sum(x==z and y!=z for x,y,z in choices),
                                  harmed=sum(x!=z and y==z for x,y,z in choices))
            summary[line]=dict(rotations=len(subset),changes=changes,area={})
            for model in ['common','sub_observed','sub_predicted','sub_skip']:
                summary[line]['area'][model]=d.loss(np.array([r['area'] for r in subset]),np.array([r['pred'][model] for r in subset]))
            for r in subset:
                if line=='all' or scope!='other_doses':continue
                k=r['dose'];m=int(r['mix']*4)-1;s=r['sentinel']
                wells=[i for i in range(3) if i!=s]
                expect=[np.log(data[line]['n'][j,m,wells,8].sum()/data[line]['n'][j,m,wells,4].sum())
                        for j in [5+k,14+k,17+k]]
                errors.extend(np.array(expect)-r['y'])
        change[scope]=summary
    allmenu={}
    for line,raw in data.items():
        entries=[]
        for dose in range(3):
            per=[]
            for m in range(3):
                x=raw['n'][[5+dose,14+dose,17+dose],m]
                w=np.log(x[:,:,8]/x[:,:,4])
                avg=np.log(x[:,:,8].sum(1)/x[:,:,4].sum(1))
                k=int(np.argmin(avg))
                per.append(dict(mix=(1+m)*.25,best=k,
                          all_well_order=bool(w[k].max() < np.delete(w,k,axis=0).min()),
                          best_gap=float(np.sort(avg)[1]-avg[k])))
            entries.append(dict(dose=dose,mixes=per))
        allmenu[line]=entries
    hashes={k:hashlib.sha256(Path(k).read_bytes()).hexdigest() for k in ['predictions.json','scores.json','selected.json']}
    subprocess.run([sys.executable,'decision.py'],check=True)
    assert all(hashlib.sha256(Path(k).read_bytes()).hexdigest()==v for k,v in hashes.items())
    assert max(abs(np.array(errors)))<1e-12 and max(abs(np.array(perturbed)))==0 and max(abs(np.array(closed)))==0
    Path('verification.json').write_text(json.dumps(dict(originals={k:v['sha'] for k,v in data.items()},
         n_source=len(errors),recomputed_max=max(abs(np.array(errors))),rescored=len(perturbed),
         max_after_relabel=max(abs(np.array(perturbed))),n_open=len(closed),
         max_after_changing_protected_midpoints=max(abs(np.array(closed))),
         choices=change,menus=allmenu,exact_replay_sha256=hashes),indent=2,default=lambda x:x.item(),allow_nan=False))


if __name__=='__main__':
    main()
