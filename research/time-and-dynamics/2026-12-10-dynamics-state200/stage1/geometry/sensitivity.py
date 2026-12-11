"""Sensitivity after development lock: static amount, independent bases, clock extrapolation."""
import json
from pathlib import Path
import numpy as np
import fit as f
def main():
    f.build();out=Path('out');cfg=json.loads((out/'frozen.json').read_text())['best']['geo'];pool=np.load('static/pool.npz');orig=np.linalg.qr(np.random.default_rng(903).normal(size=(32,32)))[0]
    base=dict(cfg);full=len(f.pool)
    model={};summary={};suite={}
    for n in (512,4096,32768,full):
        la=pool['study'][:n]; donors=pool['donor'][:n];suite[str(n)]={'assets':len(set(la)),'donor_sources':len(set(donors)),'samples':n}
        for source in ('Cuomo','Jerber','HUES8'):
            c='Cuomo' if source=='HUES8' else source
            for mode in ('own','wrong','rotate'):
                q=dict(base,n=n)
                sc,p=f.evaluate(q,'geo','test',2,c,source,mode);key=f'{source}_{n}_{mode}';summary[key]=sc;model[key]=p
    # Distinct Haar rotations preserve the projected dimension and all query neighborhoods.
    for seed in range(12):
        f.rot=np.linalg.qr(np.random.default_rng(8100+seed).normal(size=(32,32)))[0]
        for source in ('Cuomo','Jerber','HUES8'):
            c='Cuomo' if source=='HUES8' else source
            sc,p=f.evaluate(base,'geo','test',2,c,source,'rotate');key=f'{source}_random_{seed}';model[key]=p;summary[key]=sc
    f.rot=orig
    # Exclude every final calendar transition during training; extrapolate ridge's log-clock
    # terms and explicitly repeat the latest available common drift for missing stage.
    for c in ('Cuomo','Jerber'):
        old=f.stage[c,'train',1].copy();calendar=f.a['source_time_hours'][old[:,0]];final=calendar.max()
        f.stage[c,'train',1]=old[calendar<final];f.fit.cache_clear()
        cur=f.fit(c,1,base['alpha'],base['reference'],1.)
        cur[-1][final]=cur[-1][max(cur[-1])]
        depth=3 if c=='Cuomo' else 2
        for mode in ('own','wrong','rotate','trace','nogeo'):
            sc,p=f.evaluate(base,'geo','test',depth,c,c,mode);key=f'{c}_heldclock_{mode}';summary[key]=sc;model[key]=p
        f.stage[c,'train',1]=old; f.fit.cache_clear()
    (out/'sensitivity.json').write_text(json.dumps({'prefixes':suite,'scores':summary},indent=1));np.savez_compressed(out/'sensitivity_predictions.npz',**model)
    print('done',len(summary))
if __name__=='__main__':main()

