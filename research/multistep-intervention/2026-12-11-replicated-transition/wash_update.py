"""A population-level washout update with separate input and reference cultures."""
import argparse
import csv
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np

from priming_transfer import arm_rows, digest, predicted, source_model


METHODS = ("zero", "open_J", "open_no_J", "update15_J", "update15_no_J",
           "update15_fixed_J", "reverse15_J", "direct15", "full_carry", "full_fixed_J")


def registry(path):
    with np.load(path, allow_pickle=False) as f:
        names, gene_id, probe, owner = (f[k].astype(str) for k in ("gene","gene_id","probe","probe_gene"))
        by_gene = {g:set() for g in names}
        assert len(by_gene)==len(names) and len(set(probe))==len(probe)
        for p,g in zip(probe,owner):
            by_gene[g].add(p)
        assert all(by_gene.values())
        keys = {g:(gid, frozenset(by_gene[g])) for g,gid in zip(names,gene_id)}
        data = {k:f[k] for k in ("sample","unit","history","geo_vial","pheno_vial","chip")}
        if "action" in f:
            data["action"]=f["action"]
        return names, keys, data


def input_splits(arm):
    pos,neg=np.flatnonzero(arm==1),np.flatnonzero(arm==0)
    if (len(pos),len(neg))!=(6,5):
        raise ValueError("Expected six Dex-history and five vehicle-history wash samples")
    pi,ni=zip(*product(combinations(pos,3), combinations(neg,2)))
    pi,ni=np.array(pi),np.array(ni)
    pr=np.stack([np.setdiff1d(pos,r) for r in pi])
    nr=np.stack([np.setdiff1d(neg,r) for r in ni])
    assert len(pi)==200
    for p,n,r,s in zip(pi,ni,pr,nr):
        assert len(set(np.r_[p,n]) & set(np.r_[r,s]))==0 and len(set(np.r_[p,n,r,s]))==11
    return pi,ni,pr,nr


def forecast(gamma, b0, interaction, marker, wash):
    # W is only the difference of the selected wash-group means, with no held reference.
    bm=b0[marker]
    energy=float(bm@bm)
    innovation=wash[marker]-gamma*bm
    agreement=float(innovation@bm)
    correction=agreement/(2*energy) if energy>1e-14 else 0.
    posterior=gamma+correction
    # A cut and endpoint each use coefficients of [source B0, source J, observed W].
    cut=np.array([[0,0,0],[gamma,0,0],[gamma,0,0],[posterior,0,0],[posterior,0,0],
                  [posterior,0,0],[gamma-correction,0,0],[posterior,0,0],[0,0,1],[0,0,1]])
    end=cut.copy()
    end[:,1]=[0,gamma,0,posterior,0,gamma,gamma-correction,posterior,0,gamma]
    source_vectors=np.stack((b0,interaction))
    before=cut[:,:2]@source_vectors
    after=end[:,:2]@source_vectors
    # Only the two whole-wash heads can read coordinates outside the 15 markers.
    before[-2:]+=wash
    after[-2:]+=wash
    # Algebraically equivalent same-input direct head, evaluated in its expanded form.
    source_b1=b0+interaction
    direct=gamma*source_b1
    if energy>1e-14:
        direct=direct+(innovation@bm)*source_b1/(2*energy)
    np.testing.assert_allclose(after[METHODS.index("direct15")],direct,atol=2e-10)
    np.testing.assert_allclose(after[METHODS.index("update15_J")],direct,atol=2e-10)
    return before,after,posterior,cut


def identity_audit(out,wash):
    """Regrade frozen predictions without touching their parameters or late labels."""
    with np.load(out/"registration.npz",allow_pickle=False) as r:
        observed=np.column_stack((r["update_dex"],r["update_vehicle"]))
        reference=np.column_stack((r["reference_dex"],r["reference_vehicle"]))
        labels=[r[k].astype(str) for k in ("wash_geo_vial","wash_pheno_vial")]
        gsm=r["wash_samples"]; names=r["vial"].astype(str)
    if any(set(x)&set(y) for x,y in zip(observed,reference)):
        raise ValueError("A wash sample was reused as its own reference")
    clean=np.array([[not (set(lab[x])&set(lab[y])) for lab in labels]
                    for x,y in zip(observed,reference)])
    keep=np.flatnonzero(clean.all(1))
    assert (len(observed),clean[:,0].sum(),clean[:,1].sum(),len(keep))==(200,10,4,4)
    with np.load(wash,allow_pickle=False) as w:
        np.testing.assert_array_equal(gsm,w["sample"])
        chips=np.array([x.rsplit("_",1)[0] for x in w["chip"].astype(str)])
    shared_chips=[len(set(chips[x])&set(chips[y])) for x,y in zip(observed,reference)]
    chip_keep=[int(s) for s in keep if shared_chips[s]==0]
    if chip_keep!=[0]:
        raise ValueError(f"Expected only dual-vial-disjoint split 0 to share no array chip, found {chip_keep}")
    evidence={}; chip_scores={}
    for mode in ("source_units","naive_calibrated"):
        all_risk=np.load(out/(mode+"_split_mse.npy"),allow_pickle=False)
        risk=all_risk[:,keep]
        assert risk.shape==(5,4,len(METHODS),2)
        evidence[mode]={name:dict(endpoint_rmse=float(np.sqrt(risk[:,:,m,0].mean())),
            dual_id_reference_change_rmse=float(np.sqrt(risk[:,:,m,1].mean())),
            by_vial_mse={str(v):risk[i,:,m].mean(0).tolist() for i,v in enumerate(names)})
            for m,name in enumerate(METHODS)}
        one=all_risk[:,chip_keep[0]]
        chip_scores[mode]={name:dict(endpoint_rmse=float(np.sqrt(one[:,m,0].mean())),
            reference_change_rmse=float(np.sqrt(one[:,m,1].mean())),
            by_vial_mse={str(v):one[i,m].tolist() for i,v in enumerate(names)})
            for m,name in enumerate(METHODS)}
    path=out/"summary.json"
    summary=json.loads(path.read_text())
    for methods in summary["scores"].values():
        for row in methods.values():
            if "independent_change_rmse" in row:
                row["disjoint_gsm_change_rmse"]=row.pop("independent_change_rmse")
    summary.update(primary_reference="The four wash splits disjoint under both source vial labels are the strongest check. The 200-split scores prevent repeated GSM measurements only and may share underlying vials.",
        stronger_split_definition="Neither a GEO vial label nor an author phenotype vial label can appear on both wash sides. This rule uses metadata only and is identical for every prediction method.",
        vial_disjoint_splits=dict(geo_only_rule=int(clean[:,0].sum()),
            author_only_rule=int(clean[:,1].sum()),both_rules=len(keep),distinct_gsm_only=len(observed)),
        strongest_wash_splits=[dict(index=int(s),observed=sorted(gsm[observed[s]].tolist()),
            reference=sorted(gsm[reference[s]].tolist()),shared_array_chips=shared_chips[s]) for s in keep],
        wash_technical_reuse=dict(no_shared_array_chip_all_splits=shared_chips.count(0),
            no_shared_array_chip_strongest_splits=sum(shared_chips[s]==0 for s in keep)),
        acute_wash_provenance=dict(shared_literal_geo_labels=sorted(set(labels[0])&set(names)),
            shared_literal_author_labels=sorted(set(labels[1])&set(names)),
            interpretation="GEO and author vial vocabularies disagree. Literal matches across the two series do not establish identity or absence of biological overlap. No cross-study vial pairing or claim of independence across stages."),
        dual_id_disjoint_scores=evidence,
        chip_disjoint_sensitivity=dict(split=0,eligible_wash_splits=len(chip_keep),acute_vials=len(names),
            interpretation="Descriptive only. One wash partition separates both vial identities and array chips; the five acute vials all share this single wash reference.",
            scores=chip_scores))
    path.write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")


def main(source,wash,target,out):
    wn,wkey,wmeta=registry(wash)
    tn,tkey,meta=registry(target)
    common=sorted(g for g in wkey.keys()&tkey.keys() if wkey[g]==tkey[g])
    if set(meta["sample"])&set(wmeta["sample"]):
        raise ValueError("Overlapping deposited GSM identifiers")
    genes,_,templates,acute,model,_=source_model(source,np.array(common))
    if len(genes)<=15:
        raise ValueError("Insufficient shared genes for a disjoint held-out readout")
    wi={g:i for i,g in enumerate(wn)}; ti={g:i for i,g in enumerate(tn)}
    wcol=np.array([wi[g] for g in genes]); tcol=np.array([ti[g] for g in genes])
    b0,j=model["b0"],model["j"]
    groups=model["source_groups"]
    noise=(groups[0].var(0,ddof=1)+groups[2].var(0,ddof=1))/3
    strength=b0*b0-noise
    marker=np.argsort(-strength,kind="stable")[:15]
    score=np.setdiff1d(np.arange(len(genes)),marker)
    names,rows=arm_rows(meta["history"],meta["action"],meta["unit"].astype(str))
    pi,ni,pr,nr=input_splits(wmeta["history"])
    with np.load(wash,allow_pickle=False) as w:
        y=w["expression"][:,wcol]
    if not np.isfinite(y).all():
        raise ValueError("Nonfinite wash RNA on predefined matched-probe axis")
    observed=y[pi].mean(1)-y[ni].mean(1)
    reference=y[pr].mean(1)-y[nr].mean(1)
    # Each four-vial calibration receives only the two indicated naive histories.
    with np.load(target,allow_pickle=False) as t:
        cal_y=t["expression"][np.ix_(rows[:,:2].ravel(),tcol)].reshape(5,2,-1)
    source_cal=np.stack((groups[0],groups[1]),axis=1)
    raw_prior,source_gain=predicted(templates,acute,source_cal)
    acute_energy=float(acute@acute)
    np.testing.assert_allclose(source_gain,acute_energy/max(acute_energy,1e-15),atol=1e-12)
    np.testing.assert_allclose(raw_prior["raw_full"],b0+j,atol=1e-12)
    gains=[1.]
    legal=[]
    for i in range(5):
        learn=np.arange(5)!=i
        rows_used=rows[learn,:2]
        assert not np.isin(rows_used,rows[:,2]).any() and not np.isin(rows_used,rows[i]).any()
        prior,gain=predicted(templates,acute,cal_y[learn])
        np.testing.assert_allclose(prior["cal_full"],gain*(b0+j),atol=1e-12)
        gains.append(gain)
        legal.append(rows_used)
    out.mkdir(exist_ok=True,parents=True)
    # The raw forecast is common to all five vials. Calibrated forecasts get one slot per vial.
    shape=(6,200,len(METHODS),len(genes))
    endpoint=np.lib.format.open_memmap(out/"endpoints.npy",mode="w+",dtype=np.float64,shape=shape)
    cuts=np.empty(shape[:3]+(3,))
    posterior=np.empty((6,200))
    for f,gain in enumerate(gains):
        for s,measurement in enumerate(observed):
            _,endpoint[f,s],posterior[f,s],cuts[f,s]=forecast(gain,b0,j,marker,measurement)
        poisoned=observed[0].copy()
        poisoned[score]=np.nan
        other=forecast(gain,b0,j,marker,poisoned)[1]
        np.testing.assert_array_equal(endpoint[f,0,:-2],other[:-2])
    endpoint.flush()
    # Read endpoints used for scoring only after all forecasts have been written.
    with np.load(target,allow_pickle=False) as t:
        late=t["expression"][np.ix_(rows[:,2],tcol)]-t["expression"][np.ix_(rows[:,1],tcol)]
    if not np.isfinite(late).all():
        raise ValueError("Nonfinite endpoint truth; no test-based feature selection permitted")
    np.savez_compressed(out/"registration.npz",gene=genes,source_b0=b0,source_j=j,source_acute=acute,
        marker=marker,score=score,marker_signal=strength,methods=METHODS,cut_coeff=cuts,scale=gains,
        posterior=posterior,observed_wash=observed,independent_reference=reference,truth_late=late,
        update_dex=pi,update_vehicle=ni,reference_dex=pr,reference_vehicle=nr,vial=names,
        wash_samples=wmeta["sample"],wash_geo_vial=wmeta["geo_vial"],wash_pheno_vial=wmeta["pheno_vial"],
        target_samples=meta["sample"],acute_rows=rows,calibration_rows=np.stack(legal),
        matched_wash_columns=wcol,matched_target_columns=tcol)
    summary={}
    records=[]
    for mode in ("source_units","naive_calibrated"):
        per=np.empty((5,200,len(METHODS),2))
        for i,vial in enumerate(names):
            f=0 if mode=="source_units" else i+1
            for s in range(200):
                first=cuts[f,s]@np.stack([b0,j,observed[s]])
                p=endpoint[f,s]
                a=p[:,score]-late[i,score]
                d=(p-first)[:,score]-(late[i,score]-reference[s,score])
                per[i,s]=np.column_stack((np.square(a).mean(1),np.square(d).mean(1)))
            for m,name in enumerate(METHODS):
                means=per[i,:,m].mean(0)
                records.append((mode,str(vial),name,*means.tolist()))
        summary[mode]={name:dict(endpoint_rmse=float(np.sqrt(per[:,:,m,0].mean())),
            independent_change_rmse=float(np.sqrt(per[:,:,m,1].mean())),
            by_vial_mse={str(v):per[i,:,m].mean(0).tolist() for i,v in enumerate(names)})
            for m,name in enumerate(METHODS)}
        np.save(out/(mode+"_split_mse.npy"),per)
    with (out/"vial_scores.csv").open("w",newline="") as f:
        writer=csv.writer(f);writer.writerow(["scale","acute_vial","method","endpoint_mse","independent_change_mse"])
        writer.writerows(records)
    common_marker={k:dict(wash=sorted(wkey.get(k,("",set()))[1]),acute=sorted(tkey.get(k,("",set()))[1]),
                          in_axis=bool(k in genes),in_panel=bool(k in genes[marker])) for k in ("ZBTB16","FKBP5")}
    receipt=dict(sha256={k:digest(p) for k,p in (("source",source),("wash",wash),("acute",target))},
        sources="GSE119842 washout after separate histories, GSE119843 4h Dex challenge and A549 source endpoint history contrast after vehicle as a washout proxy.",
        design="200 overlapping splits of 6 prior Dex and 5 prior vehicle wash samples; 3 and 2 respectively as inputs, complementary 3 and 3 as reference. Five challenged vials; histories compared within each acute vial. Vial aliases are not joined across cohorts; disjoint wash GSMs do not establish independent donors.",
        readout="Equal genes except 15 observed markers, then equal wash splits within each acute vial, equal five acute vials. Terminal truth B_late = repeat Dex minus first Dex at 4h. Change target B_late minus separately estimated wash-history difference.",
        transfer="Gain 1 transfers source log2(1+CPM) coefficients numerically to VSN contrasts. Other gain uses only four other vials' history-naive response; all repeat-Dex outcomes hidden. Both target series were previously normalized and filtered by their authors.",
        cut_update="Top 15 by A549 B0 squared minus training variance of that contrast. The signed posterior coefficient equals gain + marker projection of wash innovation divided by twice source marker energy. Zero energy means retain the prior. Source J is fixed; the missing target vehicle-suffix/experienced arm precludes identifying a Dex interaction.",
        comparator="The matched direct rank-one linear map and update15_J are exactly equivalent. Full uses every input wash gene including scored genes on five input GSMs; this is a higher-observation comparator.",
        matched_probes_genes=len(common),shared_source_selected_genes=len(genes),scored_genes=len(score),
        selected_markers=genes[marker].tolist(),known_gene_coverage=common_marker,
        source_marker_energy=float(b0[marker]@b0[marker]),zero_energy_fallback=bool(b0[marker]@b0[marker]<=1e-14),
        source_naive_energy=acute_energy,calibration_denominator_floor=1e-15,
        limited_heads_invariant_to_hidden_wash_values=True,
        wash_dex=6,wash_vehicle=5,splits=200,acute_vials=names.tolist(),calibration_scales=dict(zip(names.tolist(),gains[1:])),
        scores=summary)
    (out/"summary.json").write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n")
    identity_audit(out,wash)


if __name__=="__main__":
    args=argparse.ArgumentParser(description=__doc__)
    for name in ("source","wash","target","out"):
        args.add_argument("--"+name,type=Path,required=True)
    args.add_argument("--rescore-only",action="store_true",help="Apply both wash-vial identity rules to an existing output")
    cli=args.parse_args()
    if cli.rescore_only:
        identity_audit(cli.out,cli.wash)
    else:
        main(cli.source,cli.wash,cli.target,cli.out)
