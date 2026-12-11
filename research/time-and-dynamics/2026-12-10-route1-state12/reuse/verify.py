"""Recompute archive-to-score joins using only the saved predictions."""
from pathlib import Path
import sys,json
import numpy as np

def main(formal,external,folder):
    fdir=Path(folder); a=np.load(fdir/'weights.npz'); panel=a['panel']; reader=a['readout']
    scores=json.loads((fdir/'summary.json').read_text())['scores']
    raw=np.load(fdir/'predictions.npz'); checked=[]
    for c,filename in [('Cuomo',formal),('Jerber',formal),('HUES8',external)]:
        with np.load(filename) as f:
            rows=f['target_x']; masks=f['target_valid']
            y=np.array([np.quantile(b[m][:,panel],[.1,.3,.5,.7,.9],axis=0).T.flatten() for b,m in zip(rows,masks)])
            r=np.array([b[m][:,reader].mean(0) for b,m in zip(rows,masks)])
            good=f['target_observed'][:,reader].all(0);g=f['group_id']
        for d in (1,2,3):
            key=f'{c}_{d}'
            if key not in scores:continue
            ix=raw[key+'_windows']; groups=g[ix[:,0]]
            for name,m in scores[key].items():
                if not isinstance(m,dict) or 'mean' not in m:continue
                expected=(r[ix[:,-1]][:,good] if 'reader' in name else y[ix[:,-1]])
                if name.endswith('swap'):
                    err=[]
                    for j in range(len(ix)):
                        v=raw[f'{key}_{name}_{j}']
                        if 'reader' in name:v=v[:,good]
                        err.append(np.mean(np.linalg.norm(v-expected[j],axis=1)/np.sqrt(v.shape[1])))
                    err=np.array(err)
                else:
                    v=raw[f'{key}_{name}']
                    if 'reader' in name:v=v[:,good]
                    err=np.linalg.norm(v-expected,axis=1)/np.sqrt(v.shape[1])
                for group in np.unique(groups):checked.append(abs(float(np.mean(err[groups==group]))-m['groups'][group]))
                result=np.mean([err[groups==u].mean() for u in np.unique(groups)])
                checked.append(abs(m['mean']-result))
    assert max(checked)<1e-9
    rec={'verified_scores':len(checked),'max_abs_difference':max(checked)}
    (fdir/'verification.json').write_text(json.dumps(rec));print(rec)

if __name__=='__main__':main(*sys.argv[1:])
