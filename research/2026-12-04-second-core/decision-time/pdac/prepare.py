import collections, csv, gzip, hashlib, json
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import openpyxl

RNA=Path('/root/autodl-tmp/lcw_functional_branch30_20261203/raw/paca.gz')
VOCAB=Path('/root/autodl-tmp/lcw_drug_scaffold.JHPyYVsE/sci-wells-2048.npz')


def main():
    wb=openpyxl.load_workbook('mmc3.xlsx',read_only=True,data_only=True)
    head,*rows=wb['SBliss_Scores'].values
    assert head[:5]==('Cell line','Epidrug','Chemodrug','ECGain_mean','SBliss_mean')
    pats=sorted({r[0] for r in rows})
    epi=sorted({r[1] for r in rows})
    chemo=sorted({r[2] for r in rows})
    assert (len(rows),len(pats),len(epi),len(chemo))==(830,17,10,5)
    ids=[r[:3] for r in rows]
    assert len(set(ids))==len(ids)
    y=np.full((2,len(pats),len(epi),len(chemo)),np.nan)
    for p,e,c,g,s,*_ in rows:
        y[:,pats.index(p),epi.index(e),chemo.index(c)]=[s,g]
    genes=np.load(VOCAB,allow_pickle=True)['genes'].astype(str)
    needed=set(genes)
    with gzip.open(RNA,'rt') as f:
        head,*first=next(csv.reader([f.readline()],delimiter='\t'))
        columns=([head]+first if head in pats else first)
        support=sorted(set(pats)&set(columns))
        assert len(support)==10
        jj=[columns.index(p) for p in support]; xp={}
        total=np.zeros(len(jj)); count=0
        for row in csv.reader(f,delimiter='\t'):
            name,vals=row[0],np.array(row[1:],float)[jj]
            total+=vals; count+=1
            if name in needed:
                assert name not in xp
                xp[name]=vals
    ax=[g for g in genes if g in xp]
    arr=np.stack([xp[g] for g in ax],axis=1)
    rna=np.full((len(pats),len(ax)),np.nan)
    for i,p in enumerate(support):
        rna[pats.index(p)]=np.log1p(arr[i]*1e6/total[i])
    np.savez_compressed('data.npz',y=y,rna=rna,pats=pats,epi=epi,chemo=chemo,genes=ax)
    r=ET.parse('paper.xml').getroot()
    links=[x.get('{http://www.w3.org/1999/xlink}href') for x in r.findall('.//supplementary-material//media')]
    meta=dict(patients=pats,epidrugs=epi,post_drugs=chemo,both_id=support,unmatched=sorted(set(pats)-set(support)),complete_menu=np.isfinite(y[0]).all(axis=1).sum(axis=1).tolist(),observations=len(rows),rna_source_columns=len(columns),expression_genes_total=count,matching_genes=len(ax),supplement_files=links,hashes={str(p):hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in ['mmc3.xlsx','paper.xml',RNA,VOCAB]})
    Path('join.json').write_text(json.dumps(meta,indent=2))
    print({k:meta[k] for k in ['observations','both_id','rna_source_columns','matching_genes','complete_menu','supplement_files']})


if __name__=='__main__':
    main()

