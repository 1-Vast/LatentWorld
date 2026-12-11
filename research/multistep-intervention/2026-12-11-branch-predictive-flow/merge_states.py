"""Post-fit cost of pooling two supported distributions of saved open-loop EKAR states."""
import argparse
import json
from pathlib import Path

import numpy as np


Q = np.array([.25,.5,.75])
H = np.array([1,3,7])


def empirical_quantiles(x, weights):
    # Weighted empirical inverse CDF with the first value reaching q.
    order = np.argsort(x, axis=0, kind="stable")
    sorted_x = np.take_along_axis(x, order, axis=0)
    mass = np.cumsum(weights[order], axis=0)
    at = (mass[None,:,:] < Q[:,None,None]*mass[-1]).sum(1)
    return np.take_along_axis(sorted_x, at, axis=0)


def standardized(a, well, group, label):
    by_arm = []
    for arm in (0,1):
        ids = np.flatnonzero((a == arm) & (group == label))
        pieces = [ids[well[ids] == w] for w in np.unique(well[ids])]
        pieces = [v for v in pieces if len(v) >= 4]
        if not pieces:
            return None
        cells = np.concatenate(pieces)
        mass = np.concatenate([np.full(len(v),1/(len(pieces)*len(v))) for v in pieces])
        by_arm.append((cells,mass))
    return by_arm


def covariate_mixture(by_arm):
    cells = np.concatenate([v[0] for v in by_arm])
    mass = np.concatenate([v[1]/2 for v in by_arm])
    return cells,mass


def diagnostics(p,w,folder):
    a,well,groups = [p[k] for k in ("arm","well","stratum")]
    strata = {s:standardized(a,well,groups,s) for s in range(4)}
    mixture = {s:covariate_mixture(v) for s,v in strata.items() if v is not None}
    observed = {}
    for s in mixture:
        observed[s] = np.stack([empirical_quantiles(p["truth_delta"][ids][:,H],mass)
                                for ids,mass in strata[s]])
    targets = w["target"]; models = ("plain","metric","response")
    result, arrays = {m:[] for m in models}, {}
    for s,(idx,mass) in mixture.items():
        arrays[f"g{s}_source_rows"] = p["source_row"][idx]
        arrays[f"g{s}_weight"] = mass
        arrays[f"g{s}_obs"] = observed[s]
    for m in models:
        z = p[m+"_open_cut_z"]; k,mu = w[m+"_k"],w[m+"_mu"]
        # Infer both plans on these same saved cut states; pool half the mass from each stratum.
        phi = -np.expm1(-(H+1)[:,None]*k[:,None,:])
        outputs = w["scale"] * np.einsum("nai,ahi->nah", mu[None,:,:]-z[:,None,:],phi)
        np.testing.assert_allclose(outputs,p[m+"_open_arm_delta"][:,:,H],rtol=1e-10,atol=1e-10)
        def predict(idx, mass):
            return np.stack([empirical_quantiles(outputs[idx,arm],mass) for arm in (0,1)])
        split = {s:predict(ids,mass) for s,(ids,mass) in mixture.items()}
        for j,(s,t) in enumerate(w["pair_ids"].astype(int)):
            if s not in split or t not in split or not np.isfinite(targets[j]):
                continue
            ids = np.r_[mixture[s][0],mixture[t][0]]
            mass = np.r_[mixture[s][1],mixture[t][1]] / 2
            pooled = predict(ids,mass)
            actual = np.stack((observed[s],observed[t]))
            original = np.stack((split[s],split[t]))
            sep_mse = float(np.mean((original-actual)**2))
            pool_mse = float(np.mean((pooled[None]-actual)**2))
            floor = float(np.mean((observed[s]-observed[t])**2)/4)
            assert pool_mse + 1e-10 >= floor
            arrays[f"{m}_pair{j}_separate"] = original
            arrays[f"{m}_pair{j}_pooled"] = pooled
            result[m].append(dict(pair=int(j),strata=[int(s),int(t)],training_distance=float(targets[j]),
                                  separate_mse=sep_mse,pooled_mse=pool_mse,excess_mse=pool_mse-sep_mse,
                                  single_distribution_oracle_mse=floor))
    np.savez_compressed(folder,**arrays)
    return result


def main(run,out):
    out.mkdir(parents=True,exist_ok=True)
    report = dict(scope="Retrospective population pooling at a saved open cut. Equal arms/wells/cells in each origin stratum; group membership uses source training cutoffs. Measured target uses weighted empirical quantiles of the held factual arm. Shares information across held cells only through pre-cut covariates. Realized target and oracle are noisy on one day.", doses={})
    for dose in ("dose10","dose1"):
        days = {}
        for folder in sorted(run.glob("held_*")):
            day = folder.name[5:]
            with np.load(folder/"weights.npz",allow_pickle=False) as w, np.load(folder/(dose+"_predictions.npz"),allow_pickle=False) as p:
                all_pairs = diagnostics(p,w,out/(dose+"_"+day+".npz"))
            by_model = {}
            for m, rows in all_pairs.items():
                t = np.array([r["training_distance"] for r in rows])
                selections = {"nearest":np.flatnonzero(t == t.min()),"farthest":np.flatnonzero(t == t.max()),
                              "all":np.arange(len(t))} if len(t) else {}
                by_model[m] = {name:{key:float(np.mean([rows[i][key] for i in ix])) for key in
                              ("separate_mse","pooled_mse","excess_mse","single_distribution_oracle_mse")}
                              for name,ix in selections.items()}
            days[day] = dict(pairs=all_pairs,grouped=by_model)
        macro = {}
        for m in ("plain","metric","response"):
            macro[m] = {}
            for label in ("nearest","farthest","all"):
                values = [v["grouped"][m][label] for v in days.values() if label in v["grouped"][m]]
                if values:
                    macro[m][label] = dict(days=len(values),**{k:float(np.mean([v[k] for v in values])) for k in values[0]})
        report["doses"][dose] = dict(by_day=days,macro=macro)
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    main(args.run,args.out)
