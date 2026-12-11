"""Separate output-span loss from errors in the reachable response coordinates."""
import argparse
import json
from pathlib import Path

import numpy as np


def project(vector, rows):
    _, singular, vt = np.linalg.svd(rows, full_matrices=False)
    rank = np.count_nonzero(singular > max(1e-12,singular.max()*1e-9))
    basis = vt[:rank]
    return (vector@basis.T)@basis, rank


def run(folder, output):
    output.mkdir(parents=True,exist_ok=True)
    logs, summary = [], {}
    with np.load(folder/"folds.npz",allow_pickle=False) as archive:
        models = archive["method"].tolist()
        cols = ("donor_index","pair_index","phase","truth","pred","states")
        for d, pair, phase, truth, pred, states in zip(*(archive[k] for k in cols)):
            full = [h for h in range(6) if phase=="seen" or h not in pair]
            prefix = str(d)+"_"+"_".join(map(str,full))+"_"
            y = truth[0]-truth[1]
            for name in ("flow_future","flow_static","direct_ridge"):
                with np.load(folder/"weights"/(prefix+name+".npz"),allow_pickle=False) as w:
                    p = np.diff(pred[models.index(name)][::-1],axis=0)[0]
                    py, rank = project(y,w["delta_w"])
                    pp,_ = project(p,w["delta_w"])
                    np.testing.assert_allclose(pp,p,atol=1e-9)
                    if name=="flow_future":
                        np.testing.assert_allclose((states[0]-states[1])@w["delta_w"],p,atol=1e-10)
                    outside = np.mean((y-py)**2)
                    inside = np.mean((py-p)**2)
                    loss = np.mean((y-p)**2)
                    np.testing.assert_allclose(outside+inside,loss,atol=1e-12)
                    logs.append((str(phase),int(d),*map(int,pair),name,int(rank),outside,inside,
                                 np.mean(y**2),loss))
    for phase in ("seen","blocked"):
        summary[phase] = {}
        for method in ("flow_future","flow_static","direct_ridge"):
            block = np.array([row[5:] for row in logs if row[0]==phase and row[4]==method])
            rank,outside,inside,truth,loss = block.mean(0)
            summary[phase][method] = dict(folds=len(block),mean_rank=rank,
                    outside_span_mse=outside,inside_span_mse=inside,zero_mse=truth,
                    truth_energy_fraction_reachable=1-outside/truth,
                    best_possible_rmse_fixed_readout=float(np.sqrt(outside)),
                    trained_rmse=float(np.sqrt(loss)))
    import csv
    with (output/"unit_decomposition.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["phase","donor","history_i","history_j","method","rank","outside","inside","truth","loss"])
        writer.writerows(logs)
    (output/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    run(args.run,args.out)
