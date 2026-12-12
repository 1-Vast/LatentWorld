"""Build the held roles by metadata and commit the two raw sheets before analysis."""
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import platform
import re

import numpy as np
import torch

from assay_sheet import rows
from sources import sha,write


FOLDER=Path('incoming/function')
DATA=FOLDER/'assays.npz'
HASHES={24:'bbc759607c333e64fa6b228c4f29c62939d27fa5d4157a937bd9944476d395ce',
        26:'92c4fdea737ba6e4499b1cb7a4f62fe21b56330323fe899908b63d5abdd93b23'}


def digest(key):
    return hashlib.sha256(key.encode()).hexdigest()


def norm(v):
    return ''.join(v.upper().split())


def gene_key(v):
    return re.sub(r'(DEL)[ACGT]+$',r'\1',norm(v))


def records(y):
    path=FOLDER/f'cf{y}.xlsx'
    assert sha(path)==HASHES[y]
    data=dict(rows(y))
    dna,protein,pos,treat,before,after,err,err2='CDEHIJMN' if y==24 else 'DEFIKLOP'
    for k,label in [(dna,'HGVS cDNA'),(protein,'HGVS protein'),(pos,'CDS position'),
                    (treat,'Treatment'),(before,'FSK, %WT'),(after,'FSK + IVA, %WT'),('T','band C, %WT')]:
        assert data[4][k].strip()==label
    pairs=range(5,1315,2) if y==24 else range(8,842,2)
    for j in pairs:
        a,b=data[j],data[j+1]
        assert a[treat]=='DMSO' and b[treat]==('ELX + TEZ' if y==24 else 'VX121+VX661')
        assert all(a[k]==b[k] for k in ('B',dna,protein,pos))
        exact=norm(a[dna])
        identity={'d'+gene_key(exact),'n'+norm(a['B'])}
        if norm(a[protein])!='NOPROTEINNAME':
            identity.add('p'+norm(a[protein]))
        codon=(int(a[pos])-1)//3+1
        def get(r):
            return [np.nan if k=='X' and r[k]=='NA' else float(r[k])
                    for k in (before,'T',after,err,'X',err2)]
        yield dict(year=y,id=exact,labels=identity,site='c'+str(codon),index=j,
                   values=np.array([get(a),get(b)]))


def components(items,sites):
    leaders={}
    parents=list(range(len(items)))
    def root(i):
        while parents[i]!=i:
            parents[i]=parents[parents[i]]
            i=parents[i]
        return i
    for i,row in enumerate(items):
        keys=row['labels']|({row['site']} if sites else set())
        for k in sorted(keys):
            j=leaders.setdefault(k,i)
            left,right=root(j),root(i)
            parents[max(left,right)]=min(left,right)
    return np.array([root(i) for i in range(len(items))])


def read():
    report=json.loads(Path('evidence/assay_registry.json').read_text())
    assert sha(DATA)==report['sha256']
    with np.load(DATA,allow_pickle=False) as z:
        return dict(z)


def main():
    items=[]
    reports={}
    for year in (24,26):
        ids=defaultdict(list)
        for row in records(year):
            ids[row['id']].append(row)
        for all_rows in ids.values():
            a=all_rows[0].copy()
            assert len({r['site'] for r in all_rows})==1
            a['labels']=set.union(*(r['labels'] for r in all_rows))
            a['values']=np.stack([r['values'] for r in all_rows]).mean(0)
            items.append(a)
        receipt=json.loads((FOLDER/f'cf{year}.xlsx.receipt.json').read_text())
        reports[str(year)]=dict(pairs=sum(map(len,ids.values())),unique=len(ids),crc_verified=True,
            repeats=sum(len(v)>1 for v in ids.values()),sha256=HASHES[year],url=receipt['final_url'],
            bytes=receipt['actual_bytes'],provider_hash=receipt['source_checksum_verified'])
    year=np.array([r['year'] for r in items])
    index=np.array([r['index'] for r in items])
    values=np.stack([r['values'] for r in items])
    assert np.isfinite(values[:,:,:3]).all()
    assert np.isnan(values).sum()==np.isnan(values[:,:,4]).sum()==1
    identity=components(items,False)
    group=components(items,True)
    train=year==24
    old=np.isin(identity,identity[train])
    known=np.isin(group,group[train])
    role=np.select([train,old,known],['development','identity','site'],'strict')
    ordered=sorted(set(group[train]),key=lambda g:digest('response/2024/'+items[g]['id']))
    folds={g:i%5 for i,g in enumerate(ordered)}
    fold=np.array([folds[g] if t else -1 for g,t in zip(group,train)])
    for f in range(5):
        assert not set(group[fold==f]) & set(group[train & (fold!=f)])
    strict=role=='strict'
    assert strict.any() and not set(group[strict])&set(group[train])
    np.savez(DATA,year=year,index=index,group=group,identity=identity,role=role,fold=fold,values=values)
    summary={t:dict(n=int((role==t).sum()),blocks=len(set(group[role==t]))) for t in sorted(set(role))}
    write('evidence/assay_registry.json',dict(workbooks=reports,roles=summary,sha256=sha(DATA),
          missing_protein_sem=1,folds=dict(Counter(map(str,fold))),memberships=digest(str(list(zip(year,index,fold,group,identity,role)))),
          duplicated_within_test=False if len(set(identity[strict]))==strict.sum() else 'roles share no training unit, internal repeats grouped',
          strict_intersection=0,fields=['function','mature_protein','post_challenge','sem_y','sem_protein','sem_post']))
    write('evidence/assay_environment.json',dict(numpy=np.__version__,torch=str(torch.__version__),
          python=platform.python_version(),verified_shape=list(values.shape),finite_means=bool(np.isfinite(values[:,:,:3]).all()),
          source={k:sha(k) for k in ['assay_registry.py','assay_sheet.py','FUNCTION.md']}))
    assert np.array_equal(read()['values'],values,equal_nan=True)
    print(summary,flush=True)


if __name__=='__main__':
    main()
