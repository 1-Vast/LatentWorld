"""Run the frozen single-drug and two-action evaluations and independently re-score saved predictions."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np


def identity(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def delta_scores(pred,end,control):
    change=pred-control
    true=end-control
    dot=((change-change.mean(1,keepdims=True))*(true-true.mean(1,keepdims=True))).sum(1)
    den=np.linalg.norm(change-change.mean(1,keepdims=True),axis=1)*np.linalg.norm(true-true.mean(1,keepdims=True),axis=1)
    corr=np.divide(dot,den,out=np.full(len(den),np.nan),where=den>0)
    return dict(pcc_delta=float(np.nanmean(corr)) if np.isfinite(corr).any() else None,
                mse=float(np.mean((pred-end)**2)),condition_pcc=[v if np.isfinite(v) else None for v in corr.tolist()])


def review(run, bench, folder):
    sys.path.insert(0,str(bench));from paper_panel import PaperPanel
    p=PaperPanel(); control=[];truth=[]
    for cell,drug in p.labels:
        tr=p.expression[(p.cell==cell)&(p.action==drug)]
        ct=p.expression[(p.cell==cell)&(p.action=="control")]
        truth.append(tr.mean(0,dtype=np.float64))
        control.append(ct.mean(0,dtype=np.float64))
    truth,control=np.stack(truth),np.stack(control)
    active,_=p.overlap(p.obs["feature"])
    axes={"official":np.arange(truth.shape[1]),"verified":p.validated,"verified_input":active}
    fdir=folder/"drug"
    methods={}
    for file in sorted(fdir.glob("*.npz")):
        d=np.load(file)
        if "pred" in d.files:
            np.testing.assert_array_equal(d["labels"],p.labels)
            methods[file.stem]=d["pred"]
    refs=[np.load(p.root/"baseline"/f"{c}-{d}.npz") for c,d in p.labels]
    for k in refs[0].files:
        if k.startswith("pred_"):
            methods["author_"+k[5:]]=np.stack([row[k] for row in refs])
    methods["vehicle"]=control.copy()
    scores={key:{method:delta_scores(a[:,ix],truth[:,ix],control[:,ix]) for method,a in methods.items()} for key,ix in axes.items()}
    pergroup={}
    for cell in p.lines:
        ix=p.labels[:,0]==cell
        pergroup[cell]={method:delta_scores(a[ix],truth[ix],control[ix])["pcc_delta"] for method,a in methods.items()}
    ret={"sciplex":scores,"sciplex_by_line_full":pergroup,"label_count":len(truth),
         "checkpoints":{f.name:identity(f) for f in run.glob("*.pt")}}
    forkdir=folder/"forks"
    report=json.loads((forkdir/"forks.json").read_text())
    rechecks=0;maxdiff=0.;all_scores={}
    for key,rows in report.items():
        weights,mode=key.rsplit("_",1)
        for row in rows:
            tag=weights+"-"+mode+"-train"+"".join(map(str,row["train"]))
            d=np.load(forkdir/(tag+".npz"))
            for name,sc in row["scores"].items():
                truth=d["truth"].reshape(-1,6,d["truth"].shape[-1])
                def measure(y,yhat,pairs):
                    per_group=[]
                    for g in range(len(y)):
                        per_group.append(np.mean([np.sqrt(np.mean(((yhat[g,i]-yhat[g,j])-(y[g,i]-y[g,j]))**2)) for i,j in pairs]))
                    return float(np.mean(per_group))
                if name=="training_mean":
                    dt=np.stack((truth[:,1]-truth[:,0],truth[:,5]-truth[:,3]),1)
                    vals={"same_first_measured_actions":float(np.sqrt(((dt-d["shared_seen_contrast"])**2).mean(2)).mean())}
                else:
                    hat=d[name].reshape(truth.shape)
                    vals={"same_first_measured_actions":measure(truth,hat,[(1,0),(5,3)]),
                          "same_first_unseen_switch":measure(truth,hat,[(2,0),(4,3)]),
                          "order":measure(truth,hat,[(2,4)]),"end_rmse":float(np.sqrt(((truth-hat)**2).mean(2)).mean())}
                for metric,num in vals.items():
                    dif=abs(sc[metric]-num);maxdiff=max(maxdiff,dif);rechecks+=1
                    if dif>5e-6:raise AssertionError((tag,name,metric,dif))
                    k=f"{weights}/{len(row['train'])}/{name}/{metric}"
                    all_scores.setdefault(k,[]).append(num)
    ret["forks"]={k:float(np.mean(v)) for k,v in all_scores.items()}
    ret["independent_fork_checks"]={"count":rechecks,"max_difference":maxdiff}
    if (run/"natural.json").exists():
        ret["natural"]=json.loads((run/"natural.json").read_text())
        for m,record in ret["natural"].items():
            d=np.load(run/(m+"-natural-test.npz"))
            np.testing.assert_allclose(record["rmse"],np.sqrt(((d["prediction"]-d["truth"])**2).mean(1)),atol=1e-6)
    (folder/"results.json").write_text(json.dumps(ret,indent=2,allow_nan=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--benchmark",type=Path,required=True)
    parser.add_argument("--wait-rc",type=Path)
    parser.add_argument("--verify-only",action="store_true")
    args=parser.parse_args()
    if args.wait_rc:
        while not args.wait_rc.is_file():
            time.sleep(20)
        if args.wait_rc.read_text().strip()!="0":raise RuntimeError("upstream training failed")
    args.out.mkdir(exist_ok=True,parents=True)
    if not args.verify_only:
        here=Path(__file__).resolve().parent
        subprocess.run([sys.executable,here/"drug.py","--run",args.run,"--out",args.out/"drug","--benchmark",args.benchmark],check=True)
        subprocess.run([sys.executable,here/"forks.py","--run",args.run,"--out",args.out/"forks"],check=True)
    review(args.run,args.benchmark,args.out)
