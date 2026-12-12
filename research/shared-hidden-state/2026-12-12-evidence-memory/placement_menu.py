"""Audit the published EKAR treatment assignment table. No outcome workbook is opened."""
from collections import Counter,defaultdict
import hashlib
import itertools
from pathlib import Path
import sys

from sources import sha,write


def inspect(legacy,book):
    sys.path.insert(0,str(legacy.resolve()))
    from prepare import workbook_rows
    expected='b7930748c5544bfe3bd8508fb15676d77f761175b4737f7056c1b4ba28cd7eee'
    assert sha(book)==expected
    days=('1','2','3')
    doses=('1','3.164','10')
    suffix={'stay':'','15':'PD 4 h before fix100nM','17':'PD 2 h before fix100nM',
            '18':'PD 1h before fix100nM'}
    names={f'EGF{d}ng/ml{label}':(d,t) for d in doses for t,label in suffix.items()}
    rows=workbook_rows(book)
    _,header=next(rows)
    wells={}
    counts=Counter()
    references=defaultdict(set)
    for row,fields in rows:
        treatment,well,day=[fields[c] for c in header]
        assert day in days and wells.setdefault((day,well),treatment)==treatment
        if treatment in names:
            counts[day,well]+=1
        if treatment=='Imaging Media' and well in {'10','15'}:
            references[day].add(well)
    assert row==71460 and all(references[d]=={'10','15'} for d in days)
    menu=[]
    for day,dose,act in itertools.product(days,doses,suffix):
        keys=sorted(k for k in counts if k[0]==day and names[wells[k]]==(dose,act))
        menu.append(dict(day=day,dose=dose,suffix=act,wells=len(keys),records=sum(counts[k] for k in keys),
                         well_ids=[k[1] for k in keys]))
    def digest(keys):
        return hashlib.sha256(repr(sorted(keys)).encode()).hexdigest()
    folds=[]
    for day in days:
        fit={k for k in counts if k[0]!=day and names[wells[k]][1]!='17'}
        test={k for k in counts if k[0]==day}
        assert not fit & test
        folds.append(dict(day=day,fit=len(fit),test=len(test),fit_sha=digest(fit),test_sha=digest(test)))
    return dict(menu=menu,folds=folds,columns=list(header.values()),registered_rows=row-1,
                four_way=sum(all(r['wells'] for r in menu if r['day']==d and r['dose']==x)
                             for d,x in itertools.product(days,doses)),
                eligible_wells=len(counts),assignments_sha256=expected,parser=sha(legacy/'prepare.py'),
                source='https://doi.org/10.6084/m9.figshare.27047617.v1',outcomes_opened=False)


if __name__=='__main__':
    write('evidence/placement_menu.json',inspect(Path(sys.argv[1]),Path(sys.argv[2])))
