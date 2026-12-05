"""Confirm identical inputs and fixed results after replacing outer-test labels."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import direct


def main():
    rows=direct.prep(json.loads(Path('predictions.json').read_text()))
    ds=json.loads(Path('direct-details.json').read_text())
    diffs=[]
    for mode,records in ds.items():
        for key in sorted({r['key'] for r in rows}):
            name,_,dose=key
            te=[r for r in rows if r['key']==key]
            if mode=='other_doses':tr=[r for r in rows if r['key'][0]==name and r['key'][2]!=dose]
            elif mode=='other_systems':tr=[r for r in rows if r['key'][0]!=name]
            else:tr=[r for r in rows if r['key'][0].split('_')[0]!=name.split('_')[0]]
            assert not {r['key'] for r in tr}.intersection({key})
            output,winner=direct.outer(tr,[dict(r,y=-r['y']+11.) for r in te])
            for ix,r in enumerate(te):
                [rec]=[z for z in records if tuple(z['source'])==key and z['mix']==r['mix']]
                assert rec['selected']==winner
                for m in output:diffs.append(float(output[m][ix]-rec['pred'][m]))
    assert max(abs(v) for v in diffs)==0
    files=['direct-details.json','direct-scores.json']
    h={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in files}
    subprocess.run([sys.executable,'direct.py'],check=True)
    assert all(hashlib.sha256(Path(k).read_bytes()).hexdigest()==v for k,v in h.items())
    Path('direct-verification.json').write_text(json.dumps(dict(protected_predictions=len(diffs),
           max_difference=max(abs(v) for v in diffs),independent_replay=h),indent=2))


if __name__=='__main__':
    main()
