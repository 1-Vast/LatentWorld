"""Verify HSPC targets, experimental units, and donor-specific and paired scores."""
import argparse
import json
from pathlib import Path

import numpy as np


PILOT = Path('/root/autodl-tmp/lcw_paired_tau_pilot/pretrain/GSE305370')
EARLIER = Path('/root/autodl-tmp/lcw_three_tests_20261202a/multiome-source')


def main(run):
    data = np.load(run/'pred.npz')
    report = json.loads((run/'result.json').read_text())
    official = np.load('/root/autodl-tmp/lcw_ema_ablation_20261204.QzePYI/data/cuomo.npz')['genes']
    donors, genes = data['donors'].astype(str), data['genes'].astype(str)
    targets, abundance_error, first96_error, samples, common = [], [], [], [], set(official)
    for donor in donors:
        days = []
        for day in (2,3,7):
            prefix = f'{donor}-{day}'
            meta = np.load(PILOT/f'{prefix}-meta.npz')
            current = np.load(PILOT/f'{prefix}-rna.npz')
            earlier = np.load(EARLIER/f'{prefix}.npz')
            assert str(meta['selection']) == 'first 192 archive rows'
            assert str(meta['donor']) == donor and int(meta['day']) == day
            assert len(set(meta['barcode'])) == 192
            np.testing.assert_array_equal(meta['barcode'][:96],earlier['rbar'])
            names = meta['gene'].astype(str)
            common.intersection_update(set(names))
            missing = sorted(set(official)-set(names))
            col = [np.flatnonzero(names==g).item() for g in genes]
            old_col = [np.flatnonzero(earlier['gene']==g).item() for g in genes]
            expr = np.zeros((192,len(genes)))
            lut = np.full(len(names),-1)
            lut[col] = np.arange(len(col))
            idx, ptr, vals = (current[k] for k in ('indices','indptr','data'))
            for n in range(192):
                sl = slice(ptr[n],ptr[n+1]); v, ids = vals[sl].astype('float64'), lut[idx[sl]]
                abundance_error.append(abs(np.expm1(v).sum()-1e4))
                np.add.at(expr[n],ids[ids>=0],v[ids>=0])
            first96_error.append(float(abs(expr[:96]-earlier['x'][:,old_col]).max()))
            days.append(expr.mean(0))
            samples.append(dict(donor=donor, day=day, nuclei=192, missing_original_genes=missing))
        targets.append(days)
    assert list(genes)==[g for g in official if g in common]
    targets=np.asarray(targets)
    truth_error=float(np.max(abs(targets-data['truth'])))
    end=targets[:,-1]; residuals=[]
    after={}
    for name,row in report['score'].items():
        err=data[name]-end
        per=np.sqrt(np.mean(err**2,1)); pairs=np.triu_indices(len(donors),1)
        contrast=np.sqrt(np.mean((err[pairs[0]]-err[pairs[1]])**2,1)).mean()
        residuals.extend(abs(per-row['per_donor']))
        residuals.extend((abs(per.mean()-row['mean']),abs(contrast-row['pair_difference'])))
        after[name]=float(per.mean())
    print(json.dumps(dict(donors=donors.tolist(),libraries=samples,distinct_observations=12*192,
        original_genes=len(official),shared_genes=len(genes),max_error_expm1_sum_vs_10000=max(abundance_error),
        max_first96_vs_earlier_independent_extraction=max(first96_error), max_target_difference=truth_error,
        checked_scores=len(residuals),max_score_difference=max(residuals),final_rmse=after),indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('run',type=Path)
    main(parser.parse_args().run)
