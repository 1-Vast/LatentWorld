"""Check frozen finite differences against autograd and interpret full-panel compatibility."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
from src.world.data import Archive
from src.world.model import decoded_rna_mean
from src.world.path_batch import advance
from src.world.trajectory import load_stepper
from run import ARCHIVE


def check(root):
    rng=np.random.default_rng(692); report={}
    for study in ("cuomo","jerber"):
        relative=[];compatible=[];random_scores=[]
        for f in range(5):
            fit=np.load(root/f"fit-{study}-{f}.npz")
            panel=np.load(ARCHIVE/"data"/f"{study}.npz")
            db=Archive(ARCHIVE/"data"/f"{study}-{f}.npz","endpoint")
            names=np.array([f"{study}/{d}/{c}" for d,c in zip(panel["donor"],panel["culture"])])
            first=[np.flatnonzero((db.data["trajectory_id"]==names[i]) & (db.data["step_index"]==0)).item()
                   for i in fit["test"]]
            second=[np.flatnonzero((db.data["trajectory_id"]==names[i]) & (db.data["step_index"]==1)).item()
                    for i in fit["test"]]
            model,_,stats=load_stepper(ARCHIVE/"weights"/f"{study}-{f}-71-reconstruct.pt","cuda")
            model.eval()
            with torch.no_grad():
                a,b=[db.batch(r,stats,"cuda",24) for r in (first,second)]
                mid=advance(model,model.world.initial_state(a["source"]),a,"pretreatment")
            e=mid["z"].new_zeros((len(first),mid["z"].shape[-1]),requires_grad=True)
            state=dict(mid,z=mid["z"]+e[:,None,:]*mid["valid"][...,None])
            end=advance(model,state,b,"pretreatment")
            y=torch.stack([stats.inverse(decoded_rna_mean(model.world,st)) for st in (state,end)],dim=1)
            j=fit["direction_geometry"]
            for _ in range(8):
                probe=rng.normal(size=tuple(y.shape))
                exact=torch.autograd.grad((y*y.new_tensor(probe)).sum(),e,retain_graph=True)[0].detach().cpu().numpy()
                approx=np.einsum("nst,nstd->nd",probe,j)
                relative.extend(np.linalg.norm(exact-approx,axis=1)/np.maximum(np.linalg.norm(exact,axis=1),1e-12))
            q=fit["mean"]/fit["scale"];q/=np.linalg.norm(q)
            permutations=np.stack([rng.permutation(q) for _ in range(100)])
            for jac in j[:,0]:
                a=(jac/fit["scale"][:,None])@fit["cov"]
                u,s,_=np.linalg.svd(a,full_matrices=False);axis=u[:,s>.001*s[0]]
                compatible.append(np.linalg.norm(q@axis))
                random_scores.append(np.median(np.linalg.norm(permutations@axis,axis=1)))
        report[study]={"derivative_checks":len(relative),"relative_gradient_median":float(np.median(relative)),
             "relative_gradient_max":float(np.max(relative)),"compatible_cos":float(np.median(compatible)),
             "gene_permuted_cos_median_of_medians":float(np.median(random_scores))}
    return report


if __name__=="__main__":
    root=Path(sys.argv[1])
    (root.parent/"gradients.json").write_text(json.dumps(check(root),indent=2))
