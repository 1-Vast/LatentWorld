"""Realign test cells by well, independently reconstruct held targets and grouped scores."""
import json
from pathlib import Path
import sys
import h5py
import numpy as np


def main(root):
    report=json.loads((root/"hl60.json").read_text())
    p=np.load(root/"hl60-pred.npz")
    errors=[]; measured=[]; short={};long={}
    source=report["data"]
    with h5py.File(root/"publisher.h5ad") as h:
        names=h["obs/_index"].asstr()[:]; idx={name:i for i,name in enumerate(names)}
        raw=h["layers/total"]
        ds=raw["data"] if isinstance(raw,h5py.Group) else raw
        for f,group in enumerate(report["order"]):
            rec=np.load(root/f"hl60-fold-{f}.npz")
            k=p["components"]==group
            truth=[]
            for _,t in p["pairs"][k]:
                row=idx[source["source_cells"][t]]
                if isinstance(raw,h5py.Group):
                    lo,hi=raw["indptr"][row:row+2]
                    gene=raw["indices"][lo:hi]; val=ds[lo:hi]
                    full=np.bincount(gene,weights=val,minlength=source["gene_columns"])
                else:
                    full=ds[row]
                truth.append(np.log1p(1e4*full[rec["genes"]]/full.sum(dtype=float)))
            truth=np.stack(truth)
            measured.append(np.abs(p["truth"][k]-truth).max())
            for key in report["scores"]:
                err=np.sqrt(np.mean((p[key][k]-truth)**2))
                errors.append(abs(err-report["per_component"][f][key]))
        day=np.array(source["source_days"])
        gap=np.diff(day[p["pairs"]],axis=1).ravel()
        for dest,sub in ((short,gap==1),(long,gap>1)):
            dest["edges"]=int(sub.sum()); dest["components"]=len(set(p["components"][sub]))
            for method in report["scores"]:
                dest[method]=float(np.mean([np.sqrt(np.mean((p[method][(p["components"]==g)&sub]-
                                            p["truth"][(p["components"]==g)&sub])**2)) for g in set(p["components"][sub])]))
    assert max(measured)<1e-5 and max(errors)<1e-6
    (root/"hl60-verification.json").write_text(json.dumps(dict(source_max=float(max(measured)),
        component_scores=len(errors),score_max=float(max(errors)),one_day=short,multiple_days=long),indent=2))


if __name__=="__main__":main(Path(sys.argv[1]))
