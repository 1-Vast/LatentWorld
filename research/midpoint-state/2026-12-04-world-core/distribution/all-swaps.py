"""Enumerate every within-culture wrong donor with the archived second transition."""
import json
import sys
from pathlib import Path

import numpy as np

from population import PANELS, STUDIES, decode, feature, kernel, repair


def second(mid, ckpt):
    ref = ckpt["ref"]
    prior = np.einsum("ij,nig->njg", ckpt["1_route"], mid - ckpt["1_center_source"])
    prior[..., 1:] *= ckpt["1_retention"]
    blocks = [(v - ckpt[f"1_f{j}_center"]) / ckpt[f"1_f{j}_scale"]
              for j, v in enumerate(feature(mid, ref[1]))]
    gram = kernel(np.concatenate(blocks, axis=1), ckpt["1_kernel_train"], str(ckpt["kernel"]))
    residual = (gram @ ckpt["1_kernel_coef"]).reshape(mid.shape)
    pred = ckpt["1_center_target"] + prior + ckpt["1_kernel_center"] + residual
    return decode(repair(pred, ref[2]), ref[2])


def main(locked):
    report = {}
    for study in STUDIES:
        observed = np.load(PANELS / (study+".npz"))
        rows, skipped, difference = {}, [], 0.
        for f in range(5):
            with np.load(locked/f"checkpoint-{study}-{f}.npz") as data:
                ckpt = dict(data)
            arrays = np.load(locked/f"{study}-{f}.npz")
            mid, base, groups, donor = [arrays[k] for k in ("midpoint","base","culture","donor")]
            update = mid - base
            target = observed["full"][arrays["test"], 2]
            own, skip = second(mid,ckpt), second(base,ckpt)
            for key, pred in (("end_composed",own),("end_skip",skip)):
                difference = max(difference,float(np.max(np.abs(pred-decode(arrays[key], ckpt["ref"][2])))))
            for group in sorted(set(groups)):
                ix = np.flatnonzero(groups==group)
                n = len(ix)
                if n == 1:
                    skipped.append(str(group))
                    continue
                assert len(set(donor[ix])) == n
                receiver, giver = np.where(~np.eye(n,dtype=bool))
                s, t = ix[receiver], ix[giver]
                wrong = second(repair(base[s] + update[t], ckpt["ref"][1]), ckpt)
                mse = ((wrong-target[s])**2).mean(1)
                # Average the MSE over other donors for each origin, then over origins and take the square root.
                per_origin = np.bincount(receiver, weights=mse, minlength=n) / (n-1)
                rows[str(group)] = dict(origins=n, ordered_pairs=len(s), own=float(np.mean((own[ix]-target[ix])**2)**.5),
                                       swap=float(per_origin.mean()**.5), skip=float(np.mean((skip[ix]-target[ix])**2)**.5))
                np.savez_compressed(locked/f"all-swaps-{study}-{group}.npz", receiver=donor[s], giver=donor[t],
                                    prediction=wrong, target=target[s], error=mse)
        assert difference < 1e-8
        mean = {k:float(np.mean([d[k] for d in rows.values()])) for k in ("own","swap","skip")}
        delta = np.array([d["own"]-d["swap"] for d in rows.values()])
        rng = np.random.default_rng(119)
        boot = rng.choice(delta, size=(10000,len(delta)), replace=True).mean(1)
        report[study] = dict(groups=rows,excluded_singletons=skipped,origins=sum(d["origins"] for d in rows.values()),
                             ordered_pairs=sum(d["ordered_pairs"] for d in rows.values()), mean=mean,
                             own_minus_swap=float(delta.mean()), own_wins_swap=int((delta<0).sum()),
                             own_wins_skip=int(sum(d["own"]<d["skip"] for d in rows.values())),
                             paired_culture_bootstrap_interval=np.quantile(boot,[.025,.975]).tolist(),
                             original_replay_max_error=difference)
    (locked.parent/"all-swaps.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main(Path(sys.argv[1]))
