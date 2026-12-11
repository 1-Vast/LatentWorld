import json
from pathlib import Path

import numpy as np

from conjunctive import ConjunctiveStudy,MARGINAL,sufficient_overlap,symmetric,whiten
from data import Panel
from estimator import Ridge
from lung import run as lung_run
from rounds import groups,summarize
from simulation import CASES,SEEDS,generator,score


def lung_gate(log):
    def basis(real,train,origin,m,scale,rr,lines,e,tab,measured_only):
        half=[]
        for i in real:
            a=rr[lines[i]+"_osi_DTP_"][:,e["ix"]]
            b=rr[lines[i]+"_DMSO_"][:,e["ix"]]
            half.append(np.stack([a[0]-b[0],a[1:].mean(0)-b[1:].mean(0)])@e["basis"]/scale)
        half=np.array(half)
        half-=half.mean(axis=0,keepdims=True)
        n=len(real)
        target=m[real]/scale
        target-=target.mean(0)
        W=whiten(target)
        target=target@W
        R=symmetric((half[:,0]@W).T@(half[:,1]@W)/n)
        # Anticipated line-to-line response changes: predict an entire unseen line's
        # midpoint from its pre-treatment RNA. Refit the intercept for every omission.
        loo=[]
        for k in range(n):
            others=real[np.arange(n)!=k]
            model=Ridge(origin[others],m[others]/scale,np.ones(len(others)),12.)
            loo.append(model(origin[real[k:k+1]])[0])
        guessed=np.array(loo)
        guessed=(guessed-guessed.mean(0))@W
        P=symmetric((target.T@target-(target-guessed).T@(target-guessed))/n)
        # Subtract the training action mean and each line's common response.
        dy=tab[real]-tab[train].mean(axis=0)
        dy-=dy.mean(axis=1,keepdims=True)
        dy-=dy.mean(axis=0,keepdims=True)
        inertia=max(float(np.sum(dy**2)/n),1e-10)
        cross=target.T@dy/n
        A=cross@cross.T/inertia
        if n<3:
            # Holding one of two groups leaves just one with measured midstate.
            # A cross-group change in slope cannot be fitted in that training fold.
            info=dict(status="two_measured_training_lines",rank=0)
            keep=np.zeros((W.shape[1],0))
        else:
            ops=[R,A] if measured_only else [P,R,A]
            keep,info=sufficient_overlap(ops,MARGINAL[1:] if measured_only else MARGINAL)
        info.update(n=n,training_lines=[lines[k] for k in real],
                    split_repeat_proxy_eigenvalues=np.linalg.eigvalsh(R).tolist(),
                    conditional_P_spectrum=np.linalg.eigvalsh(P).tolist())
        log.append(info)
        return W@keep if keep.shape[1] else np.zeros((W.shape[1],1))
    return basis


def main():
    c=json.loads(Path("frozen.json").read_text())["world"]
    p=Panel()
    study={}
    for label,measured in (("open",False),("measurement",True)):
        s=ConjunctiveStudy(p,measured_only=measured,level="plate_window")
        f=s.fit({**c,"teacher":1. if measured else c["teacher"]},p.dev)
        y=f.measured if measured else f.open
        study[label]=dict(status=s.info,Howard=summarize(groups(p,p.serial,y)),Yang=summarize(groups(p,p.yang,y)))
    lung={}
    for label,measured in (("open",False),("measurement",True)):
        log=[]
        result=lung_run(lung_gate(log),"lung-gate-"+label,measured_only=measured)
        lung[label]=dict(training_diagnostics=log,scores=result)
    sim={}
    for case in CASES:
        values=[]
        for seed in SEEDS:
            p,e,u,plate=generator(case,seed)
            p.matched_unit=u
            p.repeat_index=np.arange(len(u))%2
            s=ConjunctiveStudy(p,measured_only=True)
            model=s.fit({**c,"teacher":1.},p.dev)
            scores=score(p,model.measured,e,u,plate)
            values.append(dict(rank=s.info["rank"],rmse=scores["true_unit_rmse"]))
        sim[case]=dict(mean=float(np.mean([v["rmse"] for v in values])),ranks=[v["rank"] for v in values])
    Path("source-gate.json").write_text(json.dumps(dict(plate_window=study,lung_by_line=lung,sim_measured_only=sim),indent=2))
    print("plates",[(k,v["status"]["rank"],v["Howard"]["contrast_rmse"],v["Yang"]["contrast_rmse"]) for k,v in study.items()])
    print("lung",[(k,[v["rank"] for v in r["training_diagnostics"]]) for k,r in lung.items()])
    print("sim",sim)


if __name__=="__main__":main()
