"""Check score, prediction and checkpoint identity across two full runs."""
from pathlib import Path
import json,hashlib,sys
import numpy as np
from design import write
from panels import ROOT,BUSCH,ORIGIN,LUNG,BASE
def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as stream:
        for block in iter(lambda:stream.read(2**20),b''):h.update(block)
    return h.hexdigest()
def main(root):
    docs=['lock.json','confirmation.json','counts.json','functional.json','paired_risk.json','decision.json','audit.json']
    for n in docs:assert digest(n)==digest(root/n),n
    sets=lambda base,ext:{p.name for p in (base/'outputs').glob('*.'+ext)}
    checks={}
    for ext in ('npz','pkl'):assert sets(root,ext)==sets(Path('.'),ext)
    for name in sorted(sets(root,'npz')):
        with np.load(root/'outputs'/name) as a,np.load(Path('outputs')/name) as b:
            assert set(a.files)==set(b.files)
            for n in a.files:np.testing.assert_array_equal(a[n],b[n],err_msg=name+' '+n)
            checks[name]=len(a.files)
    weights=sets(root,'pkl')
    for n in weights:assert digest(root/'outputs'/n)==digest(Path('outputs')/n),n
    files=[ROOT/'larry-source/metadata.txt.gz',ROOT/'larry-source/clone_matrix.mtx.gz',ROOT/'larry.npz',
           ORIGIN/'panels/CellTag.npz',ORIGIN/'raw/atac.h5',ORIGIN/'raw/clone_map.csv',BUSCH/'raw/follow.rds',
           BUSCH/'raw/primary_tpm.tsv',BUSCH/'raw/second_tpm.tsv',BUSCH/'raw/alk_counts.gz',BUSCH/'results/alk.json',
           LUNG/'raw/dtp2.xlsx',BASE/'lcw_stage2_core100_20261203/results/predictions.npz']
    files.extend((LUNG/'raw').glob('*_LUNG.tsv.gz'));files.extend(p for p in [LUNG/'raw/dtp_rna.gz',LUNG/'raw/dtpRNA.get.gz'] if p.is_file())
    write('replay.json',dict(identical_jsons=docs,arrays=sum(checks.values()),per_file=checks,identical_weights=len(weights),
                             original=str(root),replay=str(Path.cwd()),numpy=np.__version__,python=sys.version,
                             sources={str(p):dict(bytes=p.stat().st_size,sha256=digest(p)) for p in files}))
if __name__=='__main__':main(Path(sys.argv[1]))

