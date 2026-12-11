"""From the remote input files, rebuild the lock and all external scores in a new directory."""
from pathlib import Path
import hashlib,json,os,shutil,subprocess,sys,tempfile
import numpy as np
from direction import sha,dump
def main():
    source=Path.cwd();base=Path(tempfile.mkdtemp(prefix='lcw_dir100_replay_',dir=source.parent))
    for s in ['direction.py','panels.py','train.py','test_measured.py','contrasts.py','audit.py','PROTOCOL.md','FOLLOWUP.md']:
        shutil.copy2(source/s,base/s)
    raw=base/'raw';raw.mkdir()
    for p in (source/'raw').iterdir():
        if p.name!='chla.pkl':(raw/p.name).symlink_to(p,target_is_directory=p.is_dir())
    for cmd in [['train.py'],['test_measured.py',sha('direction_lock.json')],['contrasts.py'],['audit.py']]:
        subprocess.run([sys.executable,*cmd],cwd=base,check=True,stdout=subprocess.DEVNULL)
    mainfiles=['direction_lock.json','measured.json','local_pairs.json','audit.json']
    for s in mainfiles:assert sha(source/s)==sha(base/s),s
    ref=source/'out';dest=base/'out';assert sorted(p.name for p in ref.iterdir())==sorted(p.name for p in dest.iterdir())
    nar=0;nweights=0;nindex=0
    for p in sorted(ref.iterdir()):
        q=dest/p.name
        if p.suffix=='.npz':
            with np.load(p) as a,np.load(q) as b:
                assert a.files==b.files
                for k in a.files:np.testing.assert_array_equal(a[k],b[k]);nar+=1
        elif p.suffix=='.npy':np.testing.assert_array_equal(np.load(p),np.load(q));nar+=1
        else:
            assert sha(p)==sha(q),p.name
            if p.suffix=='.pkl':nweights+=1
            else:nindex+=1
    checked=[]
    for manifest in ['sources.json','sarcoma_sources.json']:
        for r in json.loads((source/manifest).read_text()):
            p=source/(('raw/'+r['file']) if manifest=='sources.json' else r['file'])
            assert sha(p)==r['sha256'];checked.append(r['sha256'])
    dump('replay.json',dict(directory=str(base),main=mainfiles,identical_arrays=nar,identical_model_archives=nweights,
                            index_manifests=nindex,source_file_hashes_verified=len(checked),numpy=np.__version__))
    print('REPLAY_OK',base,flush=True)
if __name__=='__main__':main()

