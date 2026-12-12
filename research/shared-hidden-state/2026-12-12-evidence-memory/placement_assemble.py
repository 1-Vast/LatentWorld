"""Assemble time-specific EKAR roles. Only treatment metadata chooses the train/test roles."""
import json
from pathlib import Path
import sys

import numpy as np

from sources import sha,write


OUT=Path('studies/position_input')


def panel(legacy,root):
    sys.path.insert(0,str(legacy.resolve()))
    from prepare import read_selected,workbook_rows
    receipt=json.loads(Path('evidence/placement_menu.json').read_text())
    valid=json.loads(Path('evidence/placement_coverage.json').read_text())
    assert sha(root/'df_tx_MCF10A.xlsx')==receipt['assignments_sha256']
    assert sha(root/'df_erk_MCF10A.xlsx')==valid['workbook_sha256']
    key={(r['day'],w):(float(r['dose']),['stay','15','17','18'].index(r['suffix']))
         for r in receipt['menu'] for w in r['well_ids']}
    table=workbook_rows(root/'df_tx_MCF10A.xlsx')
    _,header=next(table)
    rows=[]
    for i,fields in table:
        tx,w,day=[fields[k] for k in header]
        if (day,w) in key:
            d,a=key[day,w]
        elif tx=='Imaging Media' and w in ('10','15'):
            d,a=0.,-1
        else:
            continue
        rows.append((i,int(day),int(w),d,a))
    ids,day,well,dose,arm=map(np.array,zip(*rows))
    values,names=read_selected(root/'df_erk_MCF10A.xlsx',ids,190)
    assert names==[f'df_erk{i}' for i in range(1,191)]
    result=[]
    ref={}
    for j in (1,2,3):
        controls=(day==j)&(arm==-1)
        assert set(well[controls])=={10,15}
        q1,med,q3=np.nanpercentile(1/(1+values[controls,:28]),[25,50,75])
        assert q1<q3
        ref[str(j)]=dict(samples=int(controls.sum()),median=med,iqr=q3-q1)
        for d in (1.,3.164,10.):
            mask=(day==j)&(dose==d)
            for w in np.unique(well[mask]):
                take=mask&(well==w)
                a,=np.unique(arm[take])
                signal=(med-1/(1+values[take,124:189]))/(q3-q1)
                # Only the three origin blocks can determine eligibility.
                eligible=np.isfinite(signal[:,:15]).all(1)
                assert eligible.all() and np.isfinite(signal).all()  # verified by the mask audit
                blocks=signal[eligible].reshape(-1,13,5)
                y=blocks.mean((0,2))
                # First acquisition frames on the three possible switching boundaries.
                omitted=y.copy()
                for k in (23,27,29):
                    omitted[k-18]=blocks[:,k-18,1:].mean()
                np.testing.assert_array_equal(y[:5],omitted[:5])
                result.append((j,d,w,a,y,omitted))
    data=dict(zip(['day','dose','well','arm','values','boundary'],map(np.asarray,zip(*result))))
    assert data['values'].shape==(63,13)
    return data,ref


def save(data,root):
    root.mkdir(parents=True,exist_ok=False)
    counts=[]
    np.savez_compressed(root/'query.npz',x=data['values'][:,:3],dose=data['dose'])
    np.savez_compressed(root/'observe.npz',obs=data['values'][:,3:5])
    np.savez_compressed(root/'score.npz',**data)
    for day in [1,2,3]:
        te=data['day']==day
        tr=(~te)&(data['arm']!=2)
        assert (te.sum(),tr.sum())==(21,36)
        assert np.all(te[(day-1)*21:day*21])
        assert set(data['arm'][tr])=={0,1,3}
        use={k:v[tr] for k,v in data.items() if k!='well'}
        assert not any(use['day']==day)
        np.savez_compressed(root/f'train{day}.npz',**use)
        counts.append(dict(day=day,n_train=int(tr.sum()),n_test=int(te.sum())))
    return counts


def run(legacy,root):
    data,ref=panel(legacy,root)
    n=save(data,OUT)
    query=np.load(OUT/'query.npz')
    assert set(query.files)=={'x','dose'} and query['x'].shape==(63,3)
    for j in (1,2,3):
        keep=data['day']==j
        corrupt=data['values'].copy()
        corrupt[keep,3:]=np.nan
        np.testing.assert_array_equal(corrupt[:,:3],query['x'])
        np.testing.assert_array_equal(corrupt[~keep&(data['arm']!=2)],np.load(OUT/f'train{j}.npz')['values'])
    write('evidence/position_inputs.json',dict(folds=n,calibration=ref,
          roles={p.name:sha(p) for p in sorted(OUT.glob('*.npz'))},
          query=list(query.files),assay_clock='half hour',future_poison=True))


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]))
