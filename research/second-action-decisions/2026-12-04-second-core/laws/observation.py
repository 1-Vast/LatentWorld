"""Compare raw counts to the authors' independently released handling-corrected trajectories."""
import csv
import hashlib
import json
import sys
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

import numpy as np
from scipy.optimize import linear_sum_assignment

from data import COUNTS, HOWARD, arrays

sys.path.insert(0,'/root/autodl-tmp/lcw_functional_branch30_20261203/deps')
from openpyxl import load_workbook

Z=np.load(COUNTS/'trajectories.npz')
D=arrays()
ROOT='https://raw.githubusercontent.com/brocklab/Drug-Response-Dynamics-Model-Calibration/d854c6524c0a65d705924bc2f9ff69e1c3fee1b8/'
T=json.loads((HOWARD/'howard-tree.json').read_text())
raw_source=list(csv.DictReader((HOWARD/'rows.csv').open()))
chosen=[r for r in T['tree'] if '-Cell-Count-Data/' in r['path'] and any(k in r['path'] for k in ('GH1915','GH1950','GH2003')) and any(k in r['path'] for k in ('1treat','2treat'))]
Path('authors').mkdir(exist_ok=True)
records=[];provenance=[];arrays_by_group={};bywell={};gen=np.random.default_rng(117)
for entry in chosen:
    f=Path('authors')/Path(entry['path']).name
    if not f.exists():f.write_bytes(urlopen(ROOT+quote(entry['path'])).read())
    blob=f.read_bytes()
    assert hashlib.sha1(b'blob '+str(len(blob)).encode()+b'\0'+blob).hexdigest()==entry['sha']
    p=f.name.split('_')[0];arm=int(f.name.split('_')[1][0])-1
    src=sorted([x for x in raw_source if x['plate']==p and int(x['a'])==arm],key=lambda x:x['well'])
    well=np.array([x['well'] for x in src]);inds=[list(Z[p+'_w']).index(w) for w in well]
    t=Z[p+'_t'];raw=Z[p+'_v'][:,inds]
    corrected=np.array(list(load_workbook(f,read_only=True,data_only=True).active.values),float)
    cc=corrected[:,1:];ct=corrected[:,0]+t[0]
    nearest=np.argmin(abs(t[:,None]-ct[None,:]),1)
    pre=(t<0)&(abs(t-ct[nearest])<1e-6)
    rawdiff=np.diff(np.log(raw[pre]),axis=0);corrdiff=np.diff(np.log(cc[nearest[pre]]),axis=0)
    costs=np.nanmean(abs(rawdiff[:,:,None]-corrdiff[:,None,:]),axis=0)
    ir,ic=linear_sum_assignment(costs)
    p95=float(np.quantile(costs[ir,ic],.95));assert len(np.unique(ic))==12
    separation=float(np.min(np.sort(costs,axis=1)[:,1]-costs[ir,ic]))
    provenance.append(dict(plate=p,arm=arm,git_blob=entry['sha'],source=ROOT+quote(entry['path']),matched_wells=len(inds),pre_frames=int(pre.sum()),pre_action_assignment_95_error=p95,min_next_best_distance=separation))
    use=(D['plate']==p)&(D['a']==arm)
    for ix in np.flatnonzero(use):
        j=list(well).index(D['well'][ix]);ti=[int(np.argmin(abs(t-v))) for v in (D['tm'][ix],D['te'][ix])]
        assert max(abs(ct[nearest[ti]]-t[ti]))<1e-5
        rw=raw[ti,j];corr=cc[nearest[ti],ic[j]]
        if not np.isfinite(corr).all() or min(corr)<=0:continue
        bywell[(D['group'][ix],arm,D['well'][ix])]=np.array([np.log(rw[1]/rw[0]),np.log(corr[1]/corr[0])])
    if p=='GH1950':
        h=24 if arm==0 else 48
        ti=[np.flatnonzero(t<h)[-1],np.flatnonzero(t>h)[0]]
        raw_change=np.mean(np.log(raw[ti[1]]/raw[ti[0]]))
        cd=cc[nearest[ti]][:,ic]
        corrected_change=np.nanmean(np.log(cd[1]/cd[0]))
        records.append(dict(plate=p,arm=arm,removal_hour=h,bracketing_measurements=t[ti].tolist(),raw_log_change=float(raw_change),authors_corrected_log_change=float(corrected_change)))
scores=json.loads(Path('scores.json').read_text())
for g in sorted({row[0] for row in bywell}):
    aa=[np.stack([v for (j,b,w),v in bywell.items() if j==g and b==a]) for a in (0,1)]
    dif=aa[1].mean(0)-aa[0].mean(0);boots=[]
    for x in aa:
        boots.append(x[gen.choice(len(x),(4000,len(x)))].mean(1))
    conf=np.quantile(boots[1]-boots[0],[.025,.975],axis=0)
    arrays_by_group[g]=dict(matched_pairs=[len(x) for x in aa],raw_log_growth_difference=float(dif[0]),authors_corrected_log_growth_difference=float(dif[1]),raw_95=conf[:,0].tolist(),authors_corrected_95=conf[:,1].tolist())
out=dict(series=provenance,observed_pulse_removal=records,matched_parallel_counts=arrays_by_group)
Path('observation.json').write_text(json.dumps(out,indent=2))
print(arrays_by_group,records)
