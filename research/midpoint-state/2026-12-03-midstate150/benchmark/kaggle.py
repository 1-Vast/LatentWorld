"""Independent sparsely observed PBMC action panel, frozen before reading predictions."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import h5py
import numpy as np
import torch

from paper_panel import ARCHIVE, fingerprint, score


def read_col(g):
    if isinstance(g,h5py.Group):
        codes = g["codes"][:]
        if (codes < 0).any():
            raise ValueError(f"missing categorical value in {g.name}")
        return g["categories"].asstr()[:][codes]
    return g.asstr()[:] if g.dtype.kind in "SO" else g[:]


class KagglePanel:
    def __init__(self, path, schema, verified=None):
        self.expression = np.load(path/"kaggle-expr.npy",mmap_mode="r")
        self.obs = dict(np.load(path/"kaggle-obs.npz"))
        self.cell = self.obs["condition1"]
        self.action = self.obs["condition2"]
        self.obs["replicate"] = self.obs["donor_id"]
        self.lines = sorted(set(self.cell))
        self.drugs = sorted(set(self.action)-{"control"})
        self.labels = np.array([(g,a) for g in self.lines for a in self.drugs if np.any((self.cell==g)&(self.action==a))])
        self.validated = np.arange(self.expression.shape[1]) if verified is None else np.load(verified)["verified_columns"]
        self.validated = np.array(self.validated,dtype=int)
        lookup = np.load(schema)
        validated = set(self.validated)
        idx = {s:j for j,s in enumerate(self.obs["gene"]) if j in validated}
        self.ensembl = {g:idx[s] for g,s in zip(lookup["gene"],lookup["symbol"]) if s in idx}

    def fold(self, held):
        return np.flatnonzero(self.cell != held), np.flatnonzero((self.cell == held)&(self.action == "control"))

    def overlap(self, genes):
        cols = [(self.ensembl[g],j) for j,g in enumerate(genes) if g in self.ensembl]
        return np.asarray(cols,dtype=int).reshape(-1,2).T


def prepare(path):
    raw = path/"KaggleCrossCell.h5ad"
    if fingerprint(path/"KaggleCrossCell.h5ad.gz","md5") != "37a60cd8f77687c9627ccb73a38442ee":
        raise ValueError("unexpected parent")
    with h5py.File(raw) as f:
        obs = {k:read_col(f["obs"][k]) for k in ("condition1","condition2","dose_uM","timepoint_hr","donor_id","cell_id","obs_id","well","plate_name","library_id")}
        obs = {k:(np.asarray(v,dtype=str) if v.dtype.kind=="O" else v) for k,v in obs.items()}
        genes = np.asarray(read_col(f["var/gene"]),dtype=str)
        if np.unique(genes).size != len(genes):
            raise ValueError("duplicate feature names require an explicit mapping")
        np.savez_compressed(path/"kaggle-obs.npz",gene=genes,**obs)
        x = np.lib.format.open_memmap(path/"kaggle-expr.npy","w+",dtype=np.float32,shape=f["X"].shape)
        for i in range(0,len(x),256):
            x[i:i+256] = f["X"][i:i+256]


def train(args,panel):
    sys.path.insert(0,str(args.native))
    from drug import fit
    torch.set_num_threads(1)
    names=args.models
    records={}
    for name in names:
        pred, common=[],[]
        for held in panel.lines:
            out, ref, info = fit(panel,held,args.weights/(name+".pt"),name,args.out,args.steps)
            ids = [panel.drugs.index(a) for g,a in panel.labels if g==held]
            pred.extend(out[ids])
            common.extend(ref[ids])
            records[name+":"+held]=info
        np.savez_compressed(args.out/(name+".npz"),labels=panel.labels,pred=np.stack(pred))
        if "common" not in records:
            records["common"]=hashlib.sha256(np.stack(common).tobytes()).hexdigest()
            np.savez_compressed(args.out/"common.npz",labels=panel.labels,pred=np.stack(common))
        assert records["common"]==hashlib.sha256(np.stack(common).tobytes()).hexdigest()
        (args.out/"fit.json").write_text(json.dumps(records,indent=2))
        print("finished",name,flush=True)


def evaluate(args,panel):
    end = np.stack([panel.expression[(panel.cell==g)&(panel.action==a)].mean(0,dtype=np.float64) for g,a in panel.labels])
    src = np.stack([panel.expression[(panel.cell==g)&(panel.action=="control")].mean(0,dtype=np.float64) for g,_ in panel.labels])
    models = {}
    for name in ["common",*args.models]:
        p = np.load(args.out/(name+".npz"))
        np.testing.assert_array_equal(p["labels"],panel.labels)
        models[name] = p["pred"]
    models["vehicle"] = src
    for prefix in ("authors-kaggle5000","authors-kaggle-input"):
        for method in ("baseMLP","baseReg"):
            path=args.panel/prefix/(method+".npz")
            if path.is_file():
                p = np.load(path)
                np.testing.assert_array_equal(p["labels"], panel.labels)
                models[prefix+"-"+method] = p["pred"]
    direct=args.panel/"kaggle-direct.npz"
    if direct.is_file():
        p=np.load(direct)
        np.testing.assert_array_equal(p["labels"],panel.labels)
        models["direct_origin_drug"]=p["pred"]
    tables = {}
    for suffix in ("5000","verified"):
        cols = np.arange(src.shape[1]) if suffix=="5000" else panel.validated
        tables[suffix]={k:score(v,end,src,cols,panel.labels) for k,v in models.items()}
        for row in tables[suffix].values():
            values=list(row["by_line"].values())
            correlations=[m["pcc_delta"] for m in values if m["pcc_delta"] is not None]
            row["equal_celltype"]={"mse":float(np.mean([m["mse"] for m in values])),
                "pcc_delta":float(np.mean(correlations)) if correlations else None}
    official={}
    keys={f"{a}_{g}" for g,a in panel.labels}
    with open(ARCHIVE/"official/published.tsv",newline="") as fp:
        for row in csv.DictReader(fp):
            if row["DataSet"].lower()=="kagglecrosscell" and row["op"] in keys and row["cor"] not in ("","NA","NaN"):
                official.setdefault(row["method"],{})[row["op"]]=float(row["cor"])
    if len(keys)!=24:
        raise ValueError("parent held line × drug key list changed")
    pub={k:float(np.mean(list(v.values()))) for k,v in official.items() if set(v)==keys}
    packet=dict(held_cell_types=panel.lines, measured_queries=len(keys), verified_genes=len(panel.validated),
                published_mean_PCC_delta_5000=pub, scores=tables)
    (args.out/"scores.json").write_text(json.dumps(packet,indent=2,allow_nan=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["prepare","train","evaluate"])
    parser.add_argument("--panel",type=Path,default=Path("."))
    parser.add_argument("--native",type=Path,default=Path("/root/autodl-tmp/lcw_midstate150_20261203"))
    parser.add_argument("--weights",type=Path)
    parser.add_argument("--out",type=Path,default=Path("out"))
    parser.add_argument("--verified",type=Path)
    parser.add_argument("--schema",type=Path,default=ARCHIVE.parent/"fusion/schema.npz")
    parser.add_argument("--steps",type=int,default=140)
    parser.add_argument("--models",nargs="+",default=["paired-natural","rna-natural","initial-natural","paired"])
    args=parser.parse_args()
    if args.stage=="prepare":
        prepare(args.panel)
    else:
        args.out.mkdir(exist_ok=True,parents=True)
        panel=KagglePanel(args.panel,args.schema,args.verified)
        if args.stage=="train":
            train(args,panel)
        else:
            evaluate(args,panel)
