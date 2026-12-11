"""Rebuild the scoring targets from the archived minute-level traces and observed pulse grids."""
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
OLD=HERE.parents[1]/"midpoint-prediction-diagnostics/2026-12-02-state-reuse/pulses"


def main():
    stored=json.loads((HERE/"scores.json").read_text())
    rounds=json.loads((HERE/"development.json").read_text())["rounds"]
    assert [r["i"] for r in rounds]==[0]+list(range(1,11))*2
    best=base=rounds[0]["score"]
    for r in rounds[1:]:
        assert abs(best-r["parent"])<1.e-12
        keep=r["score"]<=min(best,base)*1.01 if r["line"]=="simplify" else r["score"]<best
        assert r["accept"]==keep
        if keep:
            best=r["score"]
    largest=0.
    widths={}
    by_rep={}
    with np.load(HERE/"predictions.npz",allow_pickle=False) as arr:
        for p,n in stored["coverage"].items():
            w,r,v=[int(s[1:]) for s in p.split("_")]
            assert r>=4 and n==96
            path=HERE/"durations.npz" if w!=10 else OLD/("panel.npz" if v==1 else "complement-panel.npz")
            k=p+"_" if w!=10 else f"r{r}_"
            with np.load(path,allow_pickle=False) as raw:
                on=np.flatnonzero(raw[k+"light"])
                start=on[0]-(w if v==2 else 0)
                actions=np.isin(start+w*np.arange(19),on).astype(int)
                assert set(on)==set(start+w*np.flatnonzero(actions))
                signal=raw[k+"y"]
                end=start+w*np.arange(1,20)
                q=np.stack([signal[:,end-1].T,signal[:,end-w+w//2].T],axis=-1)
            independent={}
            for method,res in stored["scores"].items():
                guess=arr[method+"_"+p].reshape(16,n,4,2)
                values=[]
                for h in range(4):
                    error=(guess[:,:,h].astype(float)-q[h:h+16])**2
                    groups=actions[h:h+16] if h==0 else 2*actions[h-1:h+15]+actions[h:h+16]
                    values.append(np.array([np.sqrt(error[groups==g].mean((0,1))) for g in set(groups)]).mean())
                largest=max(largest,float(np.max(np.abs(np.array(values)-res[p]))))
                independent[method]=values
                widths.setdefault(w,{}).setdefault(method,[]).append(values)
            by_rep[p]=dict(swap_minus_open=list(np.subtract(independent["swap"],independent["retained"])),
                           direct_minus_open=list(np.subtract(independent["direct"],independent["retained"])))
        assert len(arr.files)==len(stored["coverage"])*len(stored["scores"])
    assert largest<1.e-7
    width={w:{m:np.mean(v,axis=0).tolist() for m,v in s.items()} for w,s in widths.items()}
    macro={m:np.mean([s[m] for s in width.values()],axis=0).tolist() for m in stored["scores"]}
    result=dict(max_error=largest,panels=len(by_rep),arrays=len(by_rep)*len(macro),by_width=width,by_panel=by_rep,macro=macro)
    (HERE/"verification.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print(largest,len(by_rep),macro["retained"],macro["direct"],macro["swap"],macro["restart"])


if __name__=="__main__":
    main()
