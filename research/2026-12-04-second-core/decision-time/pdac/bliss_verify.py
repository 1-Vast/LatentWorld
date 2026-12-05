import hashlib, json
from pathlib import Path

import numpy as np
from bliss_select import Study, item, metrics

def check():
    d=np.load('data.npz'); y=d['y']; x=d['rna']; gold=np.load('bliss-predictions.npz')
    old=json.loads(Path('bliss-results.json').read_text())
    rng=np.random.default_rng(51367); cols={}
    for context in ['rna','probe2','cross12']:
        st=Study(y,x,context)
        raw={k:gold[context+'_'+k] for k in old[context]}
        swaps=np.full(raw['rank1'].shape,np.nan)
        errors=[];n=0
        for c in range(5):
            valid=st.eligible(c)
            for h in valid:
                src=tuple(a for a in valid if a!=h)
                out,k=st.outer(h,c,True)
                # Blank every unallowed assay of the held patient while preserving availability.
                frozen=y.copy()
                allowed=st.observed(c)
                for u in range(2):
                    use=np.isfinite(frozen[u,h])&~allowed
                    frozen[u,h][use]=133.+u+h*.027
                pert=Study(frozen,x,context)
                vv=pert.outer(h,c)
                for m in vv:
                    e=abs(vv[m]-raw[m][:,h,:,c]);errors.append(e.max());n+=e.size
                ds=[]
                for donor in src:
                    changed_x=x.copy();changed_y=y.copy()
                    if context=='rna':
                        changed_x[h]=x[donor]
                    else:
                        for u in range(2):
                            changed_y[u,h][allowed]=y[u,donor][allowed]
                    wrong=Study(changed_y,changed_x,context)
                    p=wrong.fold(src,h,c)['rank1']
                    ds.append(np.stack([p[sel,z] for z,sel in enumerate(k['rank1'])]))
                swaps[:,h,:,c]=np.mean(ds,axis=0)
                # Bound cached objects. Their training parameters were refitted on protected subjects.
                st.fold.cache_clear()
        raw['swapped_rank1']=swaps
        v=metrics(st,raw); summary={}
        for k,result in v.items():
            available=result['patient_metrics']
            ref=v['rank1']['patient_metrics']
            ordered=sorted(available)
            s=np.array([ref[i][0]-available[i][0] for i in ordered])
            db=np.mean(rng.choice(s,size=(30000,len(s)),replace=True),axis=1)
            summary[k]=dict(S_regret=result['S_regret'],G_regret=result['G_regret'],D_rmse=result['D_rmse'],S_hit=result['S_hit'],rank1_delta=float(s.mean()),ci=np.quantile(db,[.025,.975]).tolist(),win_tie_loss=[int((s< -1e-9).sum()),int((abs(s)<=1e-9).sum()),int((s>1e-9).sum())])
        independent=0.; nscore=0
        for mode,p in raw.items():
            patient_rows=[]
            for h in st.all:
                r=[]
                for c in range(5):
                    z=st.menu(c); scores=p[0,h,z,c];target=y[0,h,z,c]
                    if not np.isfinite(target+scores).all():continue
                    winner=np.abs(scores-scores.max())<1e-12
                    r.append(float(np.max(target)-np.average(target[winner])))
                if r:patient_rows.append(np.mean(r));nscore+=len(r)
            independent=max(independent,abs(np.mean(patient_rows)-summary[mode]['S_regret']))
        assert max(errors)<1e-12 and independent<1e-12
        cols[context]=dict(covered=summary,independent_menu_checks=nscore,independent_error=independent,protected_values=n,protected_error=float(max(errors)))
        print(context,n,independent,max(errors),'swap',summary['swapped_rank1'],flush=True)
    cols['sources']={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path('source.pdf'),Path('paper.xml'),Path('mmc3.xlsx')]}
    Path('bliss-verification.json').write_text(json.dumps(cols,indent=2))


if __name__=='__main__':
    check()

