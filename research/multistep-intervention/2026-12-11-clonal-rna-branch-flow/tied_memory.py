"""Post hoc structural ablation: equal state retention, suffix-specific drift."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from strict_flow import balanced_route, metrics


def main(args):
    counts = sparse.load_npz(args.counts).tocsr().astype(float)
    counts = (sparse.diags(1e4 / np.asarray(counts.sum(1)).ravel()) @ counts).tocsr()
    counts.data = np.log1p(counts.data)
    records = []
    replay = 0.
    for folder in sorted(args.strict.iterdir()):
        if not folder.is_dir():
            continue
        held = folder.name
        dest = args.out / held
        dest.mkdir(exist_ok=True, parents=True)
        for fold,file in enumerate(sorted(folder.glob("fold_*.npz"))):
            with np.load(file) as f:
                tr, te, routes = f["train_start_rows"],f["train_target_rows"],f["train_route"]
                assert held not in routes
                end = np.array([r.split("to")[1] for r in routes])
                cols,mu,D = f["panel_index"][16:],f["readout_mean"],f["branch_decoder"]
                src = (counts[tr][:,cols].toarray()-mu)@D
                tgt = (counts[te][:,cols].toarray()-mu)@D
                xy,xx,centers = [],[],{}
                for a in sorted(set(end)):
                    ok = end==a
                    w = balanced_route(routes[ok])
                    x,y = src[ok],tgt[ok]
                    mx,my = w@x,w@y
                    centers[a] = mx,my
                    xy.append(w@((x-mx)*(y-my)))
                    xx.append(w@(x-mx)**2)
                var = np.mean(xx,axis=0)
                reg = max(.1*var.mean(),1e-7)
                common_rho = np.clip((np.mean(xy,axis=0)+reg*np.exp(-1))/(var+reg),np.exp(-4),1.)
                estimates={}
                saved=dict(rho=common_rho,mu=mu,D=D,test_source=f["test_source"])
                ids = {i:k for k,i in enumerate(f["test_source"])}
                clones = f["test_clone"]
                def record(metric,context,method,labels,diff):
                    for c,loss in zip(labels,(diff**2).mean(1)):
                        records.append((held,fold,metric,context,method,c,float(loss)))
                for key in (s for s in f.files if s.endswith("_test") and "__" not in s):
                    route = key[:-5]
                    a = route.split("to")[1]
                    rho = common_rho.copy()
                    if args.residual_only:
                        rho[:3] = f["branch_"+a+"_rho"][:3]
                    saved[a+"_rho"] = rho
                    mx,my = centers[a]
                    bias = my-rho*mx
                    saved[a+"_bias"] = bias
                    pos = np.array([ids[i] for i in f[key][:,0]],int)
                    for budget in ("0","A","AB"):
                        s = f["branch_"+budget+"_cut"][pos]
                        half = np.sqrt(rho)*s+bias/(1+np.sqrt(rho))
                        terminal = np.sqrt(rho)*half+bias/(1+np.sqrt(rho))
                        if len(s):
                            replay = max(replay,float(np.max(abs(terminal-(rho*s+bias)))))
                        y,change = mu+terminal@D.T,(terminal-s)@D.T
                        saved[route+"_"+budget+"_end"] = terminal
                        saved[route+"_"+budget+"_rna"] = y
                        saved[route+"_"+budget+"_change"] = change
                        estimates[route,budget] = dict(zip(f[key][:,0],y))
                        if held=="seen" or held==route:
                            record("endpoint",route,budget,clones[pos],y-f[route+"_truth"])
                            record("change",route,budget,clones[pos],change-f[route+"_actual_change"])
                for key in (s for s in f.files if s.endswith("_test") and "__" in s):
                    pair = key[:-5]
                    a,b = pair.split("__")
                    rows = f[key][:,0]
                    labels = np.array([clones[ids[i]] for i in rows])
                    truth = f[pair+"_truth"]
                    for budget in ("0","A","AB"):
                        diff = np.stack([estimates[a,budget][i]-estimates[b,budget][i] for i in rows])
                        # With partial sharing, action-by-clone differences can occupy only
                        # the three training population-mean directions.
                        centered = diff-diff[0]
                        if args.residual_only:
                            centered = centered-(centered@D[:,:3])@D[:,:3].T
                        np.testing.assert_allclose(centered,0,atol=2e-12)
                        record("branch",pair,budget,labels,diff-truth)
                        for i in range(len(rows)):
                            for j in range(i):
                                err = ((diff[i]-diff[j])-(truth[i]-truth[j]))[None,:]
                                record("clone_by_branch",pair,budget,labels[[i,j]],np.repeat(err,2,axis=0))
                np.savez_compressed(dest/file.name,**saved)
    assert replay<1e-10
    df=pd.DataFrame(records,columns=["held","fold","metric","route","method","clone","mse"])
    df.to_csv(args.out/"losses.csv",index=False)
    report=dict(max_halfstep_error=replay,seen=metrics(df[df.held=="seen"]),
                globally_held_route=metrics(df[df.held!="seen"]))
    (args.out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("strict","counts","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--residual-only",action="store_true",
                   help="Keep suffix-specific retention on the three population-mean axes.")
    main(p.parse_args())
