"""Preflight on the remote host. Reduce the signal table to missingness immediately."""
import json
from pathlib import Path
import sys

import numpy as np

from sources import sha,write


def coverage(legacy,root):
    sys.path.insert(0,str(legacy.resolve()))
    from prepare import workbook_rows
    spec=json.loads(Path('evidence/placement_menu.json').read_text())
    tx=root/'df_tx_MCF10A.xlsx'
    signal=root/'df_erk_MCF10A.xlsx'
    assert sha(tx)==spec['assignments_sha256']
    digest=sha(signal)
    assert digest=='86459c2beaf6515ed32e760bdd7d1c16b4593eebea1c509b1cc0e1b603bf44e0'
    labels={(r['day'],w):(r['dose'],r['suffix']) for r in spec['menu'] for w in r['well_ids']}
    table=workbook_rows(tx)
    _,header=next(table)
    keep={}
    for row,values in table:
        _,well,day=[values[c] for c in header]
        if (day,well) in labels:
            keep[row]=(day,well)
    assert len(keep)==sum(i['records'] for i in spec['menu'])
    table=workbook_rows(signal)
    _,header=next(table)
    assert list(header.values())==['df_erk'+str(i) for i in range(1,191)]
    cols=list(header)[124:189]
    data={k:[] for k in labels}
    def valid(v):
        return v not in (None,'','#N/A','NaN') and np.isfinite(float(v)) and float(v)!=-1.
    for row,values in table:
        if row in keep:
            data[keep[row]].append([valid(values.get(col)) for col in cols])
    assert row==spec['registered_rows']+1
    wells=[]
    for (day,well),bits in sorted(data.items()):
        basis=np.asarray(bits)
        origin=basis[:,:15].all(1)
        post=basis[origin,15:].reshape(-1,10,5).all(2)
        assert post.sum(0).min()>0
        dose,suffix=labels[day,well]
        wells.append(dict(day=day,well=well,dose=dose,suffix=suffix,source=len(basis),origin=int(origin.sum()),
                          per_block=post.sum(0).tolist(),complete=int(post.all(1).sum())))
    total={k:sum(i[k] for i in wells) for k in ('source','origin','complete')}
    return dict(workbook_sha256=digest,wells=wells,minimum_block=min(min(i['per_block']) for i in wells),
                total=total,blocks=list(range(21,31)),values_scored=False)


if __name__=='__main__':
    write('evidence/placement_coverage.json',coverage(Path(sys.argv[1]),Path(sys.argv[2])))
