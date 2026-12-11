"""Independent replay of A549-to-HPC three-arm transport and a chip sensitivity."""
import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np


# Published pheno sheet. Order within each vial is veh/veh, veh/Dex, Dex/Dex.
GSM = {
    "9": (3384995, 3384993, 3384994), "10": (3385004, 3385002, 3385001),
    "11": (3385000, 3384999, 3384998), "12": (3384997, 3384992, 3384996),
    "13": (3385006, 3385005, 3385003),
}
MARKER = {"ZBTB16": "ILMN_2402817", "FKBP5": "ILMN_1778444"}
MATRIX_SHA = "45101a59194a93e2653879cf65ed354a6b65d732ce64513bf5798d79b83ccf22"


def close(x, y):
    np.testing.assert_allclose(x, y, rtol=2e-8, atol=2e-11, equal_nan=False)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def markers_from_geo(path):
    assert digest(path) == MATRIX_SHA
    by_probe = {}
    with gzip.open(path, "rt", encoding="utf8") as f:
        for line in f:
            if line.strip() == "!series_matrix_table_begin":
                break
        reader = csv.reader(f, delimiter="\t")
        header = next(reader)
        assert header[0] == "ID_REF" and len(set(header[1:])) == 15
        for row in reader:
            if row[0] in MARKER.values():
                by_probe[row[0]] = dict(zip(header[1:], map(float, row[1:])))
            assert row[0] not in {"ILMN_1750496", "ILMN_2305407"}
    assert set(by_probe) == set(MARKER.values())
    return by_probe


def source_contrasts(path, target_genes):
    with np.load(path, allow_pickle=False) as f:
        ids = f["accession"].astype(str)
        src_genes = f["gene"].astype(str)
        counts = f["counts"].astype(float)
        log_cpm = np.log2(1+1e6*counts/counts.sum(1, keepdims=True))
        close(log_cpm*np.log(2), f["expression"])
        assert set(ids) == {f"ERR{i}" for i in range(5000295,5000307)}
        assert len(set(src_genes)) == len(src_genes)
        arm = np.array([(3,2,1,0)[(int(s[3:])-5000295)//3] for s in ids])
        np.testing.assert_array_equal(arm, 2*f["history"]+f["suffix"])
    src_col = {g:i for i,g in enumerate(src_genes)}
    tgt_col = {g:i for i,g in enumerate(target_genes)}
    shared = sorted(src_col.keys() & tgt_col.keys())
    groups = np.stack([log_cpm[arm == a][:, [src_col[g] for g in shared]] for a in range(4)])
    valid = (np.mean(groups,1)>1).any(0) & np.isfinite(groups).all((0,1))
    genes = np.asarray(shared)[valid]
    jj = np.array([tgt_col[g] for g in genes])
    x = groups[:,:,valid]
    means = x.mean(1)
    v = ((x-means[:,None])**2).sum(1)/6  # unbiased variance of each 3-library mean
    b0 = means[2]-means[0]
    b1 = means[3]-means[1]
    j = b1-b0
    acute = means[1]-means[0]
    combos = np.stack([x[3,d]-x[1,b]-(x[2,c]-x[0,a]) for a,b,c,d in product(range(3),repeat=4)])
    stable = (combos>0).all(0)|(combos<0).all(0)
    def fraction(signal, variance):
        w = np.zeros_like(signal)
        nz = signal != 0
        w[nz] = np.maximum(0, (signal[nz]**2-variance[nz])/signal[nz]**2)
        return w
    wj = fraction(j,v.sum(0))
    preds = dict(carry=b0, full=b1, soft_interaction=b0+wj*j,
        supported_interaction=b0+stable*j, both_soft=fraction(b0,v[0]+v[2])*b0+wj*j,
        direct_soft=fraction(b1,v[1]+v[3])*b1)
    power = j**2-v.sum(0)
    panels = dict(all=np.arange(len(genes)), same_sign_J=np.flatnonzero(stable),
        source_top1pct_J=np.argsort(-power,kind="stable")[:max(1,len(genes)//100)])
    for g in MARKER:
        panels[g] = np.flatnonzero(genes == g)
        assert len(panels[g]) == 1
    model = dict(b0=b0,b1=b1,j=j,weight=wj,stable=stable,min_j=combos.min(0),
        max_j=combos.max(0),source_groups=x,acute=acute)
    return genes, jj, model, preds, panels


def fold_predictions(x, tr, i, src, acute):
    true = x[i,2]-x[i,1]
    naive = x[i,1]-x[i,0]
    # Only vehicle-history arms contribute to the calibration.
    repeated = x[tr,1]-x[tr,0]
    gain = max(0., sum(np.dot(d,acute) for d in repeated)/(len(tr)*max(np.dot(acute,acute),1e-15)))
    pred = {"raw_"+key:val for key,val in src.items()}
    pred.update({"cal_"+key:gain*val for key,val in src.items()})
    pred.update(zero=np.zeros_like(acute), naive_transfer=gain*acute,
        seen_route_direct=np.mean(x[tr,2]-x[tr,1],axis=0))
    return gain, pred, true, naive


def score(store, vial, panels, preds, true, naive):
    for model, p in preds.items():
        residual = p-(naive if model=="naive_transfer" else true)
        for panel, idx in panels.items():
            if len(idx):
                store[(panel,model,vial)] = float(np.mean(residual[idx]**2))


def macro(loss):
    pooled = defaultdict(list)
    for (p,m,_),v in loss.items():
        pooled[(p,m)].append(v)
    out = {}
    for (p,m), v in pooled.items():
        out.setdefault(p,{})[m] = float(np.sqrt(np.mean(v)))
    return out


def blind_replays(source, target, names, rows, ids, jj, x, expected, out):
    # Execute the production entry point; capture its output before serialization.
    # Numerical reference predictions in expected are computed above without it.
    import priming_transfer as producer
    checked = []
    with np.load(target,allow_pickle=False) as f:
        data = {k:f[k] for k in ("expression","gene","unit","history","action")}
    with TemporaryDirectory(dir=out) as tmp:
        tmp = Path(tmp)
        for i,vial in enumerate(names):
            illegal = np.unique(np.r_[rows[:,2],rows[i]])
            modified = data["expression"].copy()
            modified[illegal] = 20 + np.arange(len(illegal))[:,None] + (np.arange(modified.shape[1])%31)[None,:]/7.
            file = tmp/"blinded.npz"
            np.savez(file, **{**data, "expression":modified})
            captures = []
            def capture(path,**fields):
                if Path(path).stem != "vial_"+vial:
                    return
                allowed = np.delete(rows[:,:2],i,axis=0)
                np.testing.assert_array_equal(fields["legal_calibration_rows"],allowed)
                for key, p in expected[vial].items():
                    if key != "seen_route_direct":
                        close(fields["pred_"+key],p)
                assert not np.allclose(fields["truth"],x[i,2]-x[i,1])
                assert not np.allclose(fields["pred_seen_route_direct"],expected[vial]["seen_route_direct"])
                captures.append(True)
            normal_predict = producer.predicted
            inputs = []
            def trace(s,a,calibration):
                fold_no = len(inputs)//2
                if fold_no == i:
                    close(calibration, modified[np.ix_(np.delete(rows[:,:2],i,axis=0).ravel(),jj)].reshape(4,2,-1))
                inputs.append(fold_no)
                return normal_predict(s,a,calibration)
            with patch.object(producer,"predicted",side_effect=trace), patch.object(np,"savez_compressed",side_effect=capture):
                producer.run(source,file,tmp/"output",False)
            assert captures == [True] and len(inputs) == 2*len(names)
            checked.append({"vial":vial,"poisoned_GSM":ids[illegal].tolist()})
    return checked


def main(source,target,run,target_matrix=None):
    published = markers_from_geo(target_matrix or target.parent.parent/"raw/hpc/GSE119843_series_matrix.txt.gz")
    with np.load(target, allow_pickle=False) as f:
        genes_t = f["gene"].astype(str)
        y, ids = f["expression"].astype(float), f["sample"].astype(str)
        assert len(set(genes_t)) == len(genes_t) and len(set(ids)) == len(ids) == 15
        names = sorted(GSM)
        row_of = {s:i for i,s in enumerate(ids)}
        rows = np.array([[row_of[f"GSM{k}"] for k in GSM[vial]] for vial in names])
        for i,vial in enumerate(names):
            r=rows[i]
            np.testing.assert_array_equal(f["unit"][r], [vial]*3)
            np.testing.assert_array_equal(f["history"][r], [0,0,1])
            np.testing.assert_array_equal(f["action"][r], [0,1,1])
            assert len({s.split("_")[0] for s in f["chip"][r]}) == (2 if vial=="12" else 1)
        for g,probe in MARKER.items():
            np.testing.assert_array_equal(f["probe"][f["probe_gene"] == g],[probe])
            close(y[:,np.flatnonzero(genes_t==g).item()], [published[probe][k] for k in ids])
    genes,jj,model,src,panels = source_contrasts(source,genes_t)
    x = y[rows][:,:,jj]
    summary = json.loads((run/"summary.json").read_text())
    assert summary["vials"] == names and digest(source)==summary["source_sha256"] and digest(target)==summary["target_sha256"]
    assert summary["genes"] == {p:len(u) for p,u in panels.items()}
    loss,drop_both,expected,gains4 = {},{},{},{}
    markers = {g:{} for g in MARKER}
    for i,name in enumerate(names):
        tr = [k for k in range(len(names)) if k!=i]
        gain,preds,true,naive = fold_predictions(x,tr,i,src,model["acute"])
        close(summary["calibration"][name],gain)
        score(loss,name,panels,preds,true,naive)
        expected[name]=preds
        with np.load(run/f"vial_{name}.npz",allow_pickle=False) as a:
            np.testing.assert_array_equal(a["genes"],genes)
            for k,v in dict(**model,target_columns=jj,target_register=rows,held=i,scale=gain,
                            legal_calibration_rows=rows[tr,:2],truth=true,naive=naive,cut=[[0,0,0],[1,0,0]]).items():
                close(a[k],v)
            assert {k[5:] for k in a.files if k.startswith("pred_")}==set(preds)
            for k,v in preds.items():close(a["pred_"+k],v)
        for g,probe in MARKER.items():
            ix = panels[g].item()
            native = [published[probe][ids[row]] for row in rows[i]]
            vals = dict(target_history=native[2]-native[1],target_naive=native[1]-native[0],
                source_vehicle_history=model["b0"][ix],source_dex_history=src["full"][ix],
                source_naive=model["acute"][ix],source_double_difference=model["j"][ix],
                safe_prediction=preds["cal_supported_interaction"][ix])
            assert set(summary["markers"][g][name])==set(vals)
            for k,v in vals.items(): close(summary["markers"][g][name][k],v)
            markers[g][name]=dict(veh_veh=native[0],veh_dex=native[1],dex_dex=native[2],
                history_at_dex=vals["target_history"],naive_dex=vals["target_naive"],
                source_history_at_dex=float(src["full"][ix]),source_J=float(model["j"][ix]))
        if name != "12":
            tr4 = [k for k in tr if names[k]!="12"]
            sg,sp,_,_ = fold_predictions(x,tr4,i,src,model["acute"])
            gains4[name]=sg
            score(drop_both,name,panels,sp,true,naive)
    jsonloss = {(p,m,v):val for p,by in summary["by_vial_mse"].items() for m,vu in by.items() for v,val in vu.items()}
    with (run/"scores.csv").open(newline="") as f:
        csvrows = list(csv.DictReader(f))
    csvloss = {(r["panel"],r["method"],r["vial"]):float(r["mse"]) for r in csvrows}
    assert len(csvrows)==len(loss) and set(loss)==set(jsonloss)==set(csvloss)
    for k,val in loss.items():
        close(jsonloss[k],val)
        close(csvloss[k],val)
    pooled = macro(loss)
    assert set(pooled)==set(summary["rmse"])
    for p,methods in pooled.items():
        assert set(methods)==set(summary["rmse"][p])
        for m,v in methods.items():close(v,summary["rmse"][p][m])
    poisoned = blind_replays(source,target,names,rows,ids,jj,x,expected,run)
    directions={}
    for g,by_vial in markers.items():
        src_sign=float(np.sign(src["full"][panels[g].item()]))
        directions[g]={}
        for group, keep in (("all",names),("without_vial12",[v for v in names if v!="12"])):
            delta=np.array([by_vial[v]["history_at_dex"] for v in keep])
            directions[g][group]=dict(n_vials=len(keep),source_history_at_dex_sign=src_sign,
                target_mean=float(delta.mean()),target_positive=int(np.sum(delta>0)),
                same_sign_as_source_history=int(np.sum(np.sign(delta)==src_sign)))
    receipt=dict(passed=True, vials=names, supported_genes=len(genes), source_choices=81,
        source_sign_stable=len(panels["same_sign_J"]), scores_checked=len(loss),
        independently_parsed_geo_matrix_sha256=MATRIX_SHA, calibration_poison_runs=poisoned,
        marker_values_by_vial=markers, marker_sign_and_mean=directions,
        estimand="Target Dex-history minus vehicle-history under the same 4 h Dex. No Dex/vehicle arm. Naive-transfer has a separate outcome; seen-route-direct sees repeat-Dex in other vials.")
    sensitivity=dict(removed_vial="12", retained_arrays=12, retained_vials=[s for s in names if s!="12"],
        score_only_drop12=macro({k:v for k,v in loss.items() if k[-1]!="12"}),
        training_and_scoring_drop12=macro(drop_both), recalibrated_scale_three_other_vials=gains4,
        scope="Fixed A549 and target processed gene universe. No vial 12 RNA in the new calibration, seen-route baseline or score; original author normalization still uses the deposited study.")
    for name,obj in (("independent_verification.json",receipt),("no_vial12_sensitivity.json",sensitivity)):
        (run/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("source","target","run"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--target-matrix",type=Path,help="Optional path to the original GSE119843 processed GEO matrix")
    main(**vars(p.parse_args()))
