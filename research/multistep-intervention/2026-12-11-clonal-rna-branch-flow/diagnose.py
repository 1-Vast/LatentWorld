"""Post-fit decomposition of same-prefix, two-clone, two-suffix RNA contrasts."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd


def reduce_scores(df):
    levels = ["held", "pair", "clone"]
    group = df.groupby(levels)[["null","projection","dot","norm","error"]].mean()
    by = group.groupby(["pair","clone"]).mean()
    def statistics(means):
        # The post hoc scalar uses the scored folds and is never a deployment estimate.
        alpha = float(means.dot_ / means.norm) if means.norm > 1e-14 else 0.
        alpha_positive = max(0., alpha)
        loss = means.null - 2 * alpha_positive * means.dot_ + alpha_positive**2 * means.norm
        return dict(rmse=float(np.sqrt(means.error)), null_rmse=float(np.sqrt(means.null)),
                    decoder_floor=float(np.sqrt(means.projection)),
                    squared_error_outside_decoder=float(means.projection / means.error),
                    best_signed_scale=alpha, best_nonnegative_scale=alpha_positive,
                    best_nonnegative_rmse=float(np.sqrt(max(0, loss))))
    table = by.rename(columns={"dot":"dot_"})
    return dict(equal_clone=statistics(table.groupby("clone").mean().mean()),
                by_route={r:statistics(g.mean()) for r,g in table.groupby("pair")},
                clones=int(df.clone.nunique()), clone_routes=len(by))


def assay_summary(path):
    assay = json.loads(path.read_text())
    summary = {}
    for stem, split in assay["splits"].items():
        summary[stem] = {}
        for threshold,s in split["strata"].items():
            folds = s["official_held_targets"]["folds"]
            parsed = []
            for key,f in folds.items():
                if not f.get("clone_by_suffix"):
                    continue
                a = f["clone_by_suffix"]
                parsed.append((key.split("/",1)[1],a["cross_product"],a["normalized_cross_product"],
                               f["common_suffix_difference"]["normalized_cross_product"]))
            tab = pd.DataFrame(parsed, columns=["route","interaction","interaction_agreement","common_agreement"])
            by = tab.groupby("route").mean() if len(tab) else tab.set_index("route")
            summary[stem][threshold] = dict(clones=s["unique_clones"], clone_routes=s["clone_route_records"],
                contributing_fold_routes=len(tab), fold_axis_paths=len(by),
                positive_interaction_paths=int((by.interaction>0).sum()),
                assay_means=by.mean().to_dict() if len(by) else {}, per_path=by.to_dict(orient="index"))
    return summary


def main(args):
    rows = []
    check = 0.
    for folder in sorted(args.strict.iterdir()):
        if not folder.is_dir():
            continue
        for file in sorted(folder.glob("fold_*.npz")):
            with np.load(file) as f:
                pos = {v:k for k,v in enumerate(f["test_source"])}
                cut = f["measured_cut"] - f["readout_mean"]
                ids = f["test_clone"]
                for key in (key for key in f.files if "__" in key and key.endswith("_test")):
                    pair = key[:-5]
                    left, right = (x.split("to")[1] for x in pair.split("__"))
                    triplets = f[key]
                    ind = [pos[x] for x in triplets[:,0]]
                    truth = f[pair+"_truth"]
                    for tag in ("plain","branch"):
                        D = f[tag+"_decoder"]
                        drho = f[tag+"_"+left+"_rho"] - f[tag+"_"+right+"_rho"]
                        for budget in ("A","AB","full_cut"):
                            z = cut @ D if budget=="full_cut" else f[tag+"_"+budget+"_cut"]
                            for j,k in itertools.combinations(range(len(ind)),2):
                                x,y = ind[j],ind[k]
                                pred = (drho * (z[x]-z[y])) @ D.T
                                if budget!="full_cut":
                                    v = f[pair+"_"+tag+"_"+budget+"_contrast"]
                                    check=max(check,float(np.max(abs(v[j]-v[k]-pred))))
                                target = truth[j]-truth[k]
                                outside = target - target@D@D.T
                                for c in (ids[x],ids[y]):
                                    rows.append((folder.name,pair,c,tag,budget,np.mean(target**2),np.mean(outside**2),
                                                 np.mean(target*pred),np.mean(pred**2),np.mean((target-pred)**2)))
    assert check < 1e-8
    df = pd.DataFrame(rows, columns=["held","pair","clone","basis","budget","null","projection","dot","norm","error"])
    df.to_csv(args.out/"pair_terms.csv", index=False)
    report = {"max_formula_error":check,"decompositions":{},"split_cells":assay_summary(args.assay)}
    for split, part in (("seen",df[df.held=="seen"]),("held",df[df.held!="seen"])):
        report["decompositions"][split] = {b+"_"+q:reduce_scores(g) for (b,q),g in part.groupby(["basis","budget"])}
    (args.out/"summary.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("strict","assay","out"):
        p.add_argument("--"+name, type=Path, required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    main(a)
