"""Frozen first-view model on recorded original and complementary schedules."""
import json
import numpy as np
from run import HERE, OFFSETS, direct_features, linear, make_fold, mlp, prediction, scores, train


def window_rows(panel, rep, pattern):
    time, y, light = [panel[f"r{rep}_{k}"] for k in ("time","y","light")]
    bits = np.array([int(c) for c in pattern])
    assert np.all(np.diff(time)==1)
    # Isolated slot sequence without any additional schedule flags between slots.
    padded = np.zeros(181,dtype=int)
    padded[::10] = bits
    start, = [i for i in range(11,len(time)-199) if np.array_equal(light[i:i+181],padded)]
    parts = []
    for slot in range(18):
        t = start+slot*10
        a,b = bits[slot:slot+2]
        x, m, e = [y[:,t+h+OFFSETS] for h in (0,10,20)]
        valid = np.flatnonzero(np.isfinite(np.column_stack([x,m,e])).all(1))
        observed = y.copy()
        observed[:,t:] = np.nan
        from_past_only = observed[valid[:,None],t+OFFSETS]
        np.testing.assert_array_equal(from_past_only,x[valid])
        info = np.column_stack([np.full(len(valid),k) for k in (rep,slot,a,b)]+[valid])
        parts.append(np.column_stack([info,from_past_only,m[valid],e[valid]]))
    return np.vstack(parts)


def main():
    rec = json.loads((HERE/"development.json").read_text())
    with np.load(HERE/"panel.npz", allow_pickle=False) as p:
        folds = {i:make_fold(p,i) for i in (1,2,3)}
        positive = "1011010011110000101"
        tr = np.vstack([window_rows(p,i,positive) for i in (1,2,3)])
        standard = np.vstack([window_rows(p,i,positive) for i in (4,5)])
    with np.load(HERE/"complement-panel.npz",allow_pickle=False) as p:
        inverse = "".join(str(1-int(i)) for i in positive)
        negative = np.vstack([window_rows(p,i,inverse) for i in (4,5)])
    test = np.vstack([standard,negative])
    step, phase = train(folds,(1,2,3),set(rec["kept"]))
    x, a, b = test[:,5:8], test[:,2], test[:,3]
    mid, opened = prediction(step,x,a,b)
    dt = direct_features(tr[:,5:8],tr[:,2],tr[:,3],phase)
    dq = direct_features(x,a,b,phase)
    estimated = dict(open=opened, reset=step(test[:,8:11],b)[:,:2],
                     flipped_second=step(mid,1-b)[:,:2],
                     direct_ridge=linear(dt,tr[:,11:13],rec["penalty"])(dq),
                     direct_mlp=mlp(dt,tr[:,11:13],dq),
                     carry=np.repeat(x[:,:1],2,axis=1))
    sequence = np.repeat(np.arange(2),[len(standard),len(negative)])
    sources = np.column_stack([sequence,test[:,:2]])
    perm = np.arange(len(test))
    for group in np.unique(sources,axis=0):
        k = np.flatnonzero((sources==group).all(1))
        perm[k] = np.roll(k,1)
    # Preserve receiver's starting level. Only swap predicted within-slot changes.
    anchor_swap = mid[perm] - x[perm,:1] + x[:,:1]
    estimated["swap_changes"] = step(anchor_swap,b)[:,:2]
    for name in ("slot_mean","slot_mean_change","slot_direct"):
        estimated[name] = np.empty_like(opened)
    for slot in range(18):
        v = tr[tr[:,1]==slot]
        k = test[:,1]==slot
        delta = v[:,11:13] - v[:,5:6]
        estimated["slot_mean"][k] = v[:,11:13].mean(0)
        estimated["slot_mean_change"][k] = x[k,:1] + delta.mean(0)
        estimated["slot_direct"][k] = x[k,:1] + linear(v[:,5:8],delta,16)(x[k])
    # Stable two-action correction independent of absolute slot/field identity.
    pooled = np.empty_like(opened)
    for pair in np.unique(tr[:,2:4],axis=0):
        v = tr[(tr[:,2:4]==pair).all(1)]
        k = (test[:,2:4]==pair).all(1)
        pooled[k] = x[k,:1] + (v[:,11:13]-v[:,5:6]).mean(0)
    estimated["pair_mean_change"] = pooled
    groups = {}
    for s,name in enumerate(("original","complement")):
        mask = sequence==s
        groups[name] = {key:scores(test[mask,:5],val[mask],test[mask,11:13])
                        for key,val in estimated.items()}
    np.savez_compressed(HERE/"schedule-predictions.npz",info=test[:,:5],sequence=sequence,
                        truth=test[:,11:13],**estimated)
    (HERE/"schedule-scores.json").write_text(json.dumps(groups,indent=2)+"\n",encoding="utf-8")
    print({n:{k:round(v["macro"],5) for k,v in methods.items()} for n,methods in groups.items()})

if __name__ == "__main__":
    main()
