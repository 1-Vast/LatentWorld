"""Compare a clean server rerun to the original, then poison held labels and check predictions."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
import confirm

root=Path(sys.argv[1]).resolve()
raw=json.loads(Path("celltag_sources.json").read_text())
expected={"rna.h5":"291133bbcca79e469f0c36a2ff3203cc193dac1b8ffb4422dd25788058a42086",
          "atac.h5":"715271ac630c6d8771f102914e43c13414726d26acbc45fec2e975d06d6a83f3",
          "clone_map.csv":"3e33a75f63c2c55ef4035fd6cb15adbb81aeb8cbc0829319806559625822fc0c"}
sources={}
for name,checksum in expected.items():
    p=Path("raw")/name;sha=hashlib.sha256(p.read_bytes()).hexdigest();assert sha==checksum
    sources[name]=dict(bytes=p.stat().st_size,sha256=sha,url=raw[name])
jsons=("lock.json","rounds.json","summary.json","audit.json","sensitivity.json","view_checks.json","celltag_join.json")
for name in jsons:
    assert json.loads(Path(name).read_text())==json.loads((root/name).read_text()),name
arrays=0
for p in sorted(Path("results").glob("*.npz")):
    with np.load(p) as a,np.load(root/p) as b:
        assert a.files==b.files
        for k in a.files:
            assert np.array_equal(a[k],b[k]),(p,k)
            arrays+=1
lock=json.loads(Path("lock.json").read_text())
z=np.load("panels/CellTag.npz");tr=np.flatnonzero(z["split"]=="train");te=np.flatnonzero(z["split"]=="test")
y=z["y"].copy();y[te]=np.roll(y[te],1,axis=0)[:,::-1]
confirm.OUT=Path("poison_check");confirm.OUT.mkdir(exist_ok=True)
score,m,w=confirm.score("CellTag",{"state":z["x"]},y,tr,te,z["group"],np.full(len(y),"one"),True,lock,np.minimum(z["rna_n"],3))
base=np.load("results/CellTag.npz");alt=np.load("poison_check/CellTag.npz")
diff=max(float(abs(base[k]-alt[k]).max()) for k in ("belief","ridge","common","gate","weights"))
assert diff==0 and score["gated_method"]==json.loads(Path("summary.json").read_text())["CellTag"]["gated_method"]
receipt=dict(equal_jsons=list(jsons),equal_arrays=arrays,poisoned_label_max_prediction_difference=diff,sources=sources,
             original=str(root),replay=str(Path.cwd()),software=dict(numpy=np.__version__,python=sys.version))
Path("replay.json").write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt))

