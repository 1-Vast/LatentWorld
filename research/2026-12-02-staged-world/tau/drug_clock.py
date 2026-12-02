"""Test a frozen developmental stage head on sci-Plex controls with visible genes only."""
import json
import sys
from pathlib import Path
import numpy as np
from clock_head import Clock

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"drug"))
from run import actions, linear_features, macro, selected_ridge, z


def main():
    clock=Clock.load(HERE/"Jerber-head.npz")
    d=np.load(HERE.parent/"drug/panel.npz",allow_pickle=False)
    rna=d["source"]
    genes=clock.w["gene"]
    cols=[np.flatnonzero(genes==g).item() for g in d["genes"]]
    source=np.full((len(rna),len(genes)),np.nan)
    source[:,cols]=rna
    tau,var,*_=clock(source)
    features=np.column_stack([tau,var])
    full=z(rna)
    target=z(d["target"])
    keys=d["drug"]
    idx=np.array([np.flatnonzero(d["chemicals"]==k).item() for k in keys])
    hours=d["labels"][:,3].astype(float)
    dose=d["labels"][:,5].astype(float)
    fd=d["fp"][idx]
    random=np.tanh(full@np.random.default_rng(1775).normal(size=(len(cols),2))/np.sqrt(len(cols)))
    designs={}
    for t,extra,name in [(hours,None,"RNA_time"),(hours,features,"RNA_time_tau"),
                         (hours,random,"RNA_time_random"),(np.zeros_like(hours),None,"RNA"),
                         (np.zeros_like(hours),features,"RNA_tau")]:
        x=linear_features(full,actions(fd,dose,t))
        designs[name]=x if extra is None else np.column_stack([x,extra])
    metrics={};arrays={}
    for name,x in designs.items():
        p=np.empty_like(full)
        for k in range(5):
            tr=(idx%5!=k)&(idx%5!=(k+1)%5); va=idx%5==(k+1)%5; te=idx%5==k
            reg,_=selected_ridge(x,target,full,tr,va,keys)
            p[te]=full[te]+reg.predict(x[te])
        metrics[name]=dict(drug_macro=macro(p,target,keys),by_hour={str(int(h)):macro(p[hours==h],target[hours==h],keys[hours==h]) for h in np.unique(hours)})
        arrays[name]=p
    arrays.update(tau=tau,variance=var)
    np.savez_compressed(HERE/"drug-clock.npz",**arrays)
    out=dict(gene_coverage=[len(cols),len(genes)],source_control_range=np.quantile(tau,[0,.5,1]).tolist(),scores=metrics)
    (HERE/"drug-clock.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
    print(out)


if __name__=="__main__":
    main()
