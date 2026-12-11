"""Independently rescore grouped raw functional menus and verify deterministic replay."""
import argparse
import hashlib
import itertools
import json
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

from prepare import LUNG
from run import write


def main(stamp):
    report=json.loads(Path(f'pretrained-{stamp}.json').read_text())
    sys.path.insert(0,str(LUNG))
    from panel import load
    lines,_,_,_,_,_,groups,_=load(LUNG)
    diffs=[]; arrays=0; rows=0
    for key in ('raw','matched','initial','rna','paired'):
        out=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
        for f,q in enumerate(itertools.combinations(range(6),2)):
            p=np.load(f'predictions/{stamp}/{key}-{f}.npz')
            assert not set(p['tr'])&set(q)
            arrays+=len(p.files)
            for i,g in enumerate(q):
                methods={k:p[k][i] for k in ['open','skip','common','direct','direct_target']}
                methods['swapped']=p['skip'][i]+p['effect'][1-i]
                if np.isfinite(p['restart'][i]).all():
                    methods['restart']=p['restart'][i]
                blocks=[r for r in groups if r[0]==g and len(r[3])>1]
                for k,pot in methods.items():
                    for _,_,_,where,score in blocks:
                        pred=pot[where]
                        choices=np.abs(pred-pred.max())<=1e-10
                        delta=score-pred
                        pairs=list(itertools.combinations(delta,2))
                        mse=sum((left-right)**2 for left,right in pairs)/len(pairs)
                        out['rmse'][k][g].append(np.sqrt(mse))
                        out['regret'][k][g].append(score.max()-score[choices].mean())
                        out['hit'][k][g].append((np.abs(score[choices]-score.max())<=1e-10).mean())
                        rows+=1
        for met,tests in out.items():
            for k,value in tests.items():
                expected=np.mean([np.mean(v) for v in value.values()])
                diffs.append(float(abs(expected-report['report'][key]['metrics'][met][k]['mean'])))
    assert max(diffs)<1e-10
    arrays_replayed=0
    for p in sorted(Path('predictions').glob('*.npz')):
        q=Path('rerun')/p
        a,b=np.load(p),np.load(q)
        assert a.files==b.files
        for name in a:
            np.testing.assert_array_equal(a[name],b[name])
            arrays_replayed+=1
    write(f'bridge-audit-{stamp}.json',dict(fresh_fold_archive_arrays_identical=arrays_replayed,
          feature_variants=5,source_cell_lines=len(lines),bootstrap_unit='cell line',held_pairs=15,
          archived_native_arrays=arrays,rescored_menu_prediction_rows=rows,
          aggregate_comparisons=len(diffs),max_score_difference=max(diffs),
          report_sha256=hashlib.sha256(Path(f'pretrained-{stamp}.json').read_bytes()).hexdigest()))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stamp',choices=('pilot','run','selected'))
    main(p.parse_args().stamp)
