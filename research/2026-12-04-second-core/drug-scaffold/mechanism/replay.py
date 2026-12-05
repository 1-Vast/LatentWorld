"""Compare independent reconstructions and refits and distinguish direction effects on ranking from yield."""
import json
from pathlib import Path
import numpy as np

def main():
    a=Path("../mechanism-locked-a");b=Path("../mechanism-locked-b")
    counts=0
    for name in ("reporters.npz","mechanism-predictions.npz","interpret.npz"):
        first=np.load(a/name);second=np.load(b/name);assert first.files==second.files
        for k in first.files:
            x=first[k];y=second[k]
            assert np.array_equal(x,y,equal_nan=True) if x.dtype.kind in "fc" else np.array_equal(x,y)
            counts+=1
    records=["mechanism-results.json","audit.json","interpret.json"]
    assert all((a/k).read_bytes()==(b/k).read_bytes() for k in records)
    p=np.load(b/"mechanism-predictions.npz");tot=sets=top=gains=0
    for k in p.files:
        if not k.endswith("/swaps"):continue
        key=k[:-6];chosen=np.argsort(np.round(p[key+"/activity and residual direction"],12),kind="stable")[:3];gold=p[key+"/gold"]
        for v in p[k]:
            s=np.argsort(np.round(v,12),kind="stable")[:3]
            tot+=1;sets+=int(set(chosen)!=set(s));top+=int(chosen[0]!=s[0]);gains+=int(gold[chosen].min()!=gold[s].min())
    same=0;eligible=0
    for row in p["GDSC/gold"]:
        flags=np.flatnonzero(np.isfinite(row))
        if len(flags)<3:continue
        u=p["GDSC/activity and residual direction"][flags];v=p["GDSC/activity only"][flags]
        eligible+=1;same+=int(np.array_equal(np.argsort(u,kind="stable")[:3],np.argsort(v,kind="stable")[:3]))
    result=dict(identical_arrays=counts,identical_json=records,all_cyclic_menu_swaps=tot,
        swaps_changing_three_recommended=sets,swaps_changing_first=top,swaps_changing_best_of_three_measured=gains,
        GDSC_equal_top_three_in_exact_order=same,GDSC_eligible=eligible)
    Path("replay.json").write_text(json.dumps(result,indent=2));print(result)

if __name__=="__main__":main()
