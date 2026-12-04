"""Audit the previously frozen local direct fit and its endpoint-only submodels."""
import json
from pathlib import Path

import numpy as np

from local_control import predict
from phase import CARRY, GAIN, error
import run


def kernels(train):
    ref = np.mean(train,axis=0)
    first, second = np.diff(ref,axis=0)
    stages = (first>=0).astype(int)*2+(second>=0)
    f = np.column_stack((first,second))
    dist = np.sum((f[:,None]-f[None,:])**2,axis=2)
    n = dist[dist>0]
    band = np.median(n)/4 if len(n) else 1.
    weights = [np.ones_like(dist),stages[:,None]==stages[None,:],np.eye(len(stages)),
               np.exp(-dist/max(band,1e-10))]
    return [w/w.sum(axis=1,keepdims=True) for w in weights]


def best_for_kernel(train, dx, dy, query, kernel):
    best = None
    for prior in (0.01,0.25):
        for gain in GAIN:
            for carry in CARRY:
                d = error(predict(train,dx,kernel,prior,carry,gain),dy)
                if best is None or d < best[0]-1e-12:
                    best = d, predict(train,query,kernel,prior,carry,gain), [prior,gain,carry]
    return best


def parameters_for_subset(rows, indices):
    best = indices[0]
    for idx in indices[1:]:
        if rows[idx][0] < rows[best][0]-1e-12:
            best=idx
    return best


def fits(train, dx, dy, query):
    """Return the same 160 candidate predictions grouped into their four searches."""
    return [best_for_kernel(train,dx,dy,query,k) for k in kernels(train)]


def endpoint_only(train):
    """Interpolate reference midpoint; the four kernel budgets and endpoint data stay identical."""
    data=np.array(train,copy=True)
    data[:,1]=(train[:,0]+train[:,2])/2
    return data


def local_controls(train, dx, dy, query):
    full = fits(train,dx,dy,query)
    only = fits(endpoint_only(train),dx,dy,query)
    choices={"all":(full,list(range(4))),"restricted":(full,[0,2]),"endpoint_shapes":(only,list(range(4)))}
    result={f"kernel_{i}":v[1] for i,v in enumerate(full)}
    result.update({f"endpoint_kernel_{i}":v[1] for i,v in enumerate(only)})
    for name,(values,ids) in choices.items():
        i=parameters_for_subset(values,ids)
        result[name]=values[i][1]
    return result


def main():
    rows = []
    for key, fold in run.folds():
        train,dx,dy,q,_,groups,_=run.training(fold)
        snapshot=np.load(Path("local-control")/(key+".npz"))
        expected=snapshot["parameters"]
        true_kernel=int(expected[0])
        full = fits(train,dx,dy,q)
        reduced = fits(endpoint_only(train),dx,dy,q)
        selected = parameters_for_subset(full,list(range(4)))
        assert selected==true_kernel
        np.testing.assert_array_equal(full[true_kernel][2],expected[1:])
        np.testing.assert_array_equal(full[true_kernel][1],snapshot["pred"])
        restricted=parameters_for_subset(full,[0,2])
        end_selected=parameters_for_subset(reduced,list(range(4)))
        for i in (0,2):
            np.testing.assert_array_equal(reduced[i][1],full[i][1])
        pred=local_controls(train,dx,dy,q)
        for i in (0,2):
            np.testing.assert_array_equal(pred[f"kernel_{i}"],reduced[i][1])
        prior,gain,carry=expected[1:]
        no_middle_middle_fixed=predict(train,q,kernels(endpoint_only(train))[true_kernel],prior,carry,gain)
        pred["endpoint_shapes_fixed"]=no_middle_middle_fixed
        y=run.outcomes(fold)
        scores={name:error(v,y) for name,v in pred.items()}
        for g in sorted(set(groups)):
            mask=np.array(groups)==g
            scores={name:error(v[mask],y[mask]) for name,v in pred.items()}
            rows.append(dict(study=g,key=key,selected_kernel=true_kernel,restricted_kernel=restricted,
                             endpoint_shapes_kernel=end_selected,scores=scores,
                             max_pred_change_without_24=float(np.max(np.abs(pred["restricted"][mask]-pred["all"][mask]))),
                             max_pred_change_endpoint_shapes=float(np.max(np.abs(pred["endpoint_shapes"][mask]-pred["all"][mask])))))
    panels=sorted({r["key"].split("_fold")[0] for r in rows})
    means={}
    for panel in panels:
        subset=[r for r in rows if r["key"].split("_fold")[0]==panel]
        means[panel]={name:float(np.mean([r["scores"][name] for r in subset])) for name in rows[0]["scores"]}
        print(panel, means[panel]["kernel_3"], means[panel]["endpoint_kernel_3"])
    run.write(Path("local-attribution.json"),dict(means=means,rows=rows))


if __name__=="__main__":
    main()
