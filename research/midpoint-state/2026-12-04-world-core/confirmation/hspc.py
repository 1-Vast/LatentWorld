"""Locked transport-family replication on GSE305370 using the original 128-gene assay."""
import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.sparse import load_npz
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"distribution"))
from population import Ridge, Transfer, avg, decode, feature, ordinary, partition, repair


def freeze(dev, out):
    rows = [r for ds in ("cuomo","jerber") for r in json.loads((dev/(ds+".json")).read_text())["folds"]]
    counts = {name:Counter(tuple(r["selected"][name]["params"]) for r in rows) for name in rows[0]["selected"]}
    chosen = {n:sorted(c,key=lambda t:(-c[t],t))[0] for n,c in counts.items()}
    out.write_text(json.dumps(chosen,indent=2))


def execute(config, out):
    cfg = json.loads(config.read_text())
    root = Path("/root/autodl-tmp/lcw_paired_tau_pilot/pretrain/GSE305370")
    panel = np.load("/root/autodl-tmp/lcw_ema_ablation_20261204.QzePYI/data/cuomo.npz")["genes"]
    donors = np.array(["13176","27678","31800","32606"])
    common = set(panel)
    for d in donors:
        for day in (2,3,7):
            with np.load(root/f"{d}-{day}-meta.npz") as meta:
                common.intersection_update(meta["gene"])
    panel = np.array([g for g in panel if g in common])
    cells, hashes = [],{}
    for d in donors:
        seq = []
        for day in (2,3,7):
            prefix = str(root/f"{d}-{day}")
            with np.load(prefix+"-meta.npz") as meta:
                pos = {g:i for i,g in enumerate(meta["gene"])}
                assert str(meta["donor"].ravel()[0])==d and int(meta["day"].ravel()[0])==day
            fn = Path(prefix+"-rna.npz")
            x = load_npz(fn)[:,[pos[g] for g in panel]].toarray().astype(float)
            assert np.isfinite(x).all()
            hashes[fn.name] = hashlib.sha256(fn.read_bytes()).hexdigest()
            seq.append(x)
        cells.append(seq)
    truth = np.array([[v.mean(0) for v in s] for s in cells])
    predictions = {}
    for i in range(len(donors)):
        tr = np.flatnonzero(np.arange(len(donors))!=i)
        w = np.full(len(tr),1/len(tr))
        s,refs,_ = partition(cells,tr,donors,2403+i)
        np.testing.assert_allclose(decode(s,refs),truth,rtol=1e-7,atol=1e-7)
        x,y,z = s[tr].transpose(1,0,2,3)
        q = s[i:i+1,0]
        res = {}
        for name in ("structured_direct","composed","ordinary_steps","direct","mean_direct"):
            par = cfg[name]
            if name in ("structured_direct","composed"):
                if name=="structured_direct":
                    for route in ("learn","identity","permuted"):
                        f = Transfer(x,z,refs[0],refs[2],w,*par,routing=route)
                        res[name if route=="learn" else route] = decode(f(q),refs[2])
                else:
                    a = Transfer(x,y,*refs[:2],w,*par)
                    b = Transfer(y,z,*refs[1:],w,*par)
                    res[name] = decode(b(a(q)),refs[2])
                    res["skip"] = decode(b(repair(avg(w,y)+q-avg(w,x),refs[1])),refs[2])
                    res["restart"] = decode(b(s[i:i+1,1]),refs[2])
            else:
                lam,kind,mode = par
                if name=="ordinary_steps":
                    a = ordinary(x,y,refs[0],w,lam,kind,mode)
                    b = ordinary(y,z,refs[1],w,lam,kind,mode)
                    res[name] = decode(b(repair(a(q),refs[1])),refs[2])
                else:
                    f = ordinary(x,z,refs[0],w,lam,kind,mode,y)
                    res[name] = decode(f(q),refs[2])
        dst,src = truth[tr,2].mean(0),truth[tr,0].mean(0)
        residual = truth[tr,0]-src
        res["common"] = dst[None,:]
        res["carry"] = dst+(truth[i:i+1,0]-src)
        penalty,lam,kind = cfg["structured_direct"]
        var = np.mean(residual**2,axis=0)
        coef = np.clip(np.mean(residual*(truth[tr,2]-dst),axis=0)/(var+penalty*var.mean()+1e-5),-2,2)
        prior = lambda v: dst+(decode(v,refs[0])-src)*coef
        corr = Ridge(feature(x,refs[0]),truth[tr,2]-prior(x),w,lam,kind)
        res["gene_carry"] = prior(q)+corr(feature(q,refs[0]))
        for name, pred in res.items():
            predictions.setdefault(name,[]).append(pred[0])
    final = {n:np.stack(v) for n,v in predictions.items()}
    true = truth[:,2]
    pairs = np.triu_indices(len(true),1)
    def diff(v):
        return v[pairs[0]]-v[pairs[1]]
    table = {n:dict(per_donor=np.sqrt(np.mean((v-true)**2,axis=1)).tolist(),
                    mean=float(np.sqrt(np.mean((v-true)**2,axis=1)).mean()),
                    pair_difference=float(np.sqrt(np.mean((diff(v)-diff(true))**2,axis=1)).mean()))
             for n,v in final.items()}
    np.savez_compressed(out/"pred.npz",**final,truth=truth,genes=panel,donors=donors)
    (out/"result.json").write_text(json.dumps(dict(score=table,genes=len(panel),counts=[[len(v) for v in s] for s in cells],
                            donors=donors.tolist(),hashes=hashes,config=cfg),indent=2,allow_nan=False))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode",choices=["freeze","score"])
    p.add_argument("src",type=Path)
    p.add_argument("out",type=Path)
    a = p.parse_args()
    (freeze if a.mode=="freeze" else execute)(a.src,a.out)
