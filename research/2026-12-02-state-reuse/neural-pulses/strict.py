"""Paired versus strictly unavailable newly measured midpoints in the fitting set."""
import json
import numpy as np
from bridge import HERE, dump, estimate, fit, rows, scores, sha


def main():
    v = rows((1, 2, 3))
    keep = v[:, 1] % 3 == v[:, 0]-1
    v = v[keep]
    unique_times = lambda shifts: {(int(r[0]), int(r[4]), int(r[1]*10+dt)) for r in v for dt in shifts}
    observed = unique_times((-11,-5,-1,15,19))
    mids = unique_times((5,9))
    assert not observed.intersection(mids)
    n = json.loads((HERE / "development.json").read_text())["selected_updates"]
    results, arrays = {}, {}
    for mode in ("paired","end_only"):
        trained = fit(mode, 7, v[:,5:8], v[:,2:4], v[:,11:13], v[:,8:11] if mode=="paired" else None, n)
        results[mode] = {}
        for complement, name in [(False,"original"),(True,"complement")]:
            q = rows((4,5),complement)
            outputs = estimate(*trained, q[:,5:8], q[:,2:4], mode)
            results[mode][name] = {}
            for k, val in outputs.items():
                target = q[:,8:10] if k=="midpoint" else q[:,11:13]
                results[mode][name][k] = scores(q[:,:5],val[:,:2],target)
                arrays[f"{mode}_{name}_{k}"] = val[:,:2]
    np.savez_compressed(HERE / "strict-predictions.npz", training_info=v[:,:5], **arrays)
    dump(HERE / "strict.json", dict(count=len(v), unique_middle_values=len(mids), overlap=0,
         seed=7, updates=n, results=results, protocol_sha256=sha(HERE/"STRICT.md"),
         array_sha256=sha(HERE/"strict-predictions.npz")))
    print(len(v), {m:{s:{k:v["macro"] for k,v in d.items()} for s,d in e.items()} for m,e in results.items()})


if __name__ == "__main__":
    main()
