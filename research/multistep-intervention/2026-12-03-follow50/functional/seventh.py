import csv,gzip,json,hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
R=Path('raw');records=json.loads((R/'relay.json').read_text())
for f in records:assert hashlib.sha256((R/f['name']).read_bytes()).hexdigest()==f['sha']
meta={r[0]:r[1:] for r in csv.reader(gzip.open(R/'metadata.gz','rt'),delimiter='\t') if r and r[0].startswith('!Sample')}
items=[]
for i in (0,1):
    ids=meta['!Sample_geo_accession'][i]
    assert meta['!Sample_source_name_ch1'][i]=='11-18 cells, treated with DMSO'
    assert ids==f'GSM{1595839+i}'
    path=next(R.glob(ids+'*gz')); A=defaultdict(float)
    for r in csv.DictReader(gzip.open(path,'rt'),delimiter='\t'):A[r['gene_id']]+=float(r['TPM'])
    items.append(A)
genes=np.array(sorted(set(items[0])&set(items[1])))
values=np.stack([np.log2(1+np.array([a[g] for g in genes])) for a in items])
np.savez_compressed(R/'seventh.npz',genes=genes,expr=values.mean(0),replicas=values)
print(len(genes),np.corrcoef(*values)[0,1])
