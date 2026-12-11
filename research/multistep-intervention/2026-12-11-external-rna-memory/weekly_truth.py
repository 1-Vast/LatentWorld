"""Independent RNA contrast and disjoint-library carry-forward checks for GSE117123."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd


COUNT_SHA = "d9de3f9f8615bf0a2acad79b52c8293c01cf17f6591d1afbe42f806860eea805"
META_SHA = "8ce93f9f9f5a966c550b9b8ab8accb89bda8247a611c4a18f7e638e6686d8e17"


def read_weekly(count_file, matrix):
    for p,h in ((count_file,COUNT_SHA),(matrix,META_SHA)):
        if sha256(p.read_bytes()).hexdigest()!=h:
            raise ValueError(f"Unexpected GEO input: {p}")
    with gzip.open(matrix,"rt",encoding="utf8") as handle:
        meta=defaultdict(list)
        for row in csv.reader(handle,delimiter="\t"):
            if row and row[0].startswith("!Sample_"):
                meta[row[0]].append(row[1:])
    titles,=meta["!Sample_title"]
    gsms,=meta["!Sample_geo_accession"]
    drugs,=[v for v in meta["!Sample_characteristics_ch1"] if all(s.startswith("drug treatment: ") for s in v)]
    raw=pd.read_csv(count_file,sep="\t",keep_default_na=False)
    genes=raw["Ensembl.gene.ID"].to_numpy(str)
    symbols=raw.symbol.to_numpy(str)
    assert len(set(genes))==len(genes)==60675 and len(set(gsms))==len(titles)==29
    samples,lookup,cols=[],{},[]
    for title,gsm,treatment in zip(titles,gsms,drugs,strict=True):
        match=re.fullmatch(r"Week_([234])_(continuous|Intermittent_DrugOn|Intermittent_DrugOff)_rep_([123])",title)
        if not match:
            continue
        week,arm,rep=int(match[1]),"C" if match[2]=="continuous" else "I",int(match[3])
        action=[]
        for molecule,days in re.findall(r"(500nM LGX818|DMSO) for (\d+)d",treatment):
            assert int(days)%7==0
            action.extend([int(molecule!="DMSO")]*(int(days)//7))
        np.testing.assert_array_equal(action,[1]*week if arm=="C" else [1,0,1,0][:week])
        col=title
        if week==3 and arm=="I":
            assert gsm==f"GSM{3271580+rep}" and title not in raw.columns
            col=title.replace("DrugOn","DrugOff")
        assert col in raw and (week,arm,rep) not in lookup
        lookup[week,arm,rep]=len(cols)
        cols.append(col)
        samples.append(dict(gsm=gsm,title=title,count_column=col,week=week,arm=arm,rep=rep,schedule=action))
    expected={(t,a,r) for t,a,r in product((2,3,4),"CI",(1,2,3))}-{(4,"C",3)}
    assert set(lookup)==expected
    counts=raw[cols].to_numpy().T
    assert counts.dtype.kind in "iu" and (counts>=0).all()
    return genes,symbols,samples,lookup,counts


def contrast(lookup,t,c,i):
    v=np.zeros(len(lookup))
    for arm,ids,sign in (("C",c,1),("I",i,-1)):
        for j in ids:
            v[lookup[t,arm,j]]+=sign/len(ids)
    return v


def metrics(a,b,ab,same_action):
    # Pooled uncentered inner products are averaged equally over all selected contrast pairs and genes.
    cosine=ab/np.sqrt(a*b) if a>0 and b>0 else None
    gain=ab/a if a>0 else None
    err=lambda value:float(np.sqrt(max(0,value)))
    return dict(zero_rmse=err(b),carry_rmse=err(a+b-2*ab),
        relative_mse_gain_over_zero=float((2*ab-a)/b) if b>0 else None,
        cosine=float(cosine) if cosine is not None else None,
        angle_degrees=float(np.degrees(np.arccos(np.clip(cosine,-1,1)))) if cosine is not None else None,
        rms_amplitude_ratio=float(np.sqrt(b/a)) if a>0 else None,
        signed_source_retention=float(gain) if gain is not None else None,
        scalar_span_oracle_residual_rmse=err(b-ab*ab/a) if a>0 else err(b),
        history_blind_common_endpoint_floor_rmse=err(b)/2 if same_action else None)


def comparisons(lookup,week,other):
    reps=lambda t,arm:tuple(n for n in (1,2,3) if (t,arm,n) in lookup)
    src={a:reps(week,a) for a in "CI"}
    tgt={a:reps(other,a) for a in "CI"}
    rows=[]
    def add(group,c,i,h,j):
        rows.append((group,(c,i,h,j),contrast(lookup,week,c,i),contrast(lookup,other,h,j)))
    add("all_available_condition_means",src["C"],src["I"],tgt["C"],tgt["I"])
    for n in sorted(set(tgt["C"]) & set(tgt["I"])):
        add("disjoint_source_mean_to_one_target_number",tuple(r for r in src["C"] if r!=n),
            tuple(r for r in src["I"] if r!=n),(n,),(n,))
    for c,i,h,j in product(src["C"],src["I"],tgt["C"],tgt["I"]):
        disjoint=not ({c,i}&{h,j})
        if c==i and h==j:
            label="single_same_number_within_arm_pair_"+("disjoint_weeks" if disjoint else "shared_week_number")
        else:
            label="single_different_number_between_arms_"+("disjoint_weeks" if disjoint else "overlapping_week_numbers")
        add(label,(c,),(i,),(h,),(j,))
    return rows


def main(args):
    genes,symbols,samples,lookup,counts=read_weekly(args.counts,args.matrix)
    freq=Counter(symbols)
    loc={s:i for i,s in enumerate(symbols) if s and freq[s]==1}
    panels,coverage={},{}
    for k in range(5):
        p=args.strict/"seen"/f"fold_{k}.npz"
        with np.load(p,allow_pickle=False) as f:
            names=f["targets"].astype(str)
        assert len(set(names))==len(names)==64
        idx=np.array([loc[g] for g in names if g in loc],int)
        if not len(idx):
            raise ValueError("No uniquely mapped WM989 target genes")
        label=f"wm_fold{k}"
        panels[label]=idx
        coverage[label]=dict(genes=len(idx),requested=64,matched_symbols=symbols[idx].tolist(),
                             missing_or_ambiguous=[str(g) for g in names if g not in loc],fold_sha256=sha256(p.read_bytes()).hexdigest())
    panels["all_gene_ids"]=np.arange(len(genes))
    coverage["all_gene_ids"]=dict(genes=len(genes),selection="All author gene IDs including zero counts; unique symbols are needed only for cross-study panels.")
    d=counts.sum(1,dtype=np.int64)
    queries={(t,s):comparisons(lookup,t,s) for t,s in ((2,3),(3,4),(2,4))}
    vecs={t:{r:contrast(lookup,t,(r,),(r,)) for r in (1,2,3) if (t,"C",r) in lookup} for t in (2,3,4)}
    report=dict(samples=samples,coverage=coverage,counts_sha256=COUNT_SHA,matrix_sha256=META_SHA,
       primary="log_per10k / wm_fold0 / W2_to_W3 / disjoint_source_mean_to_one_target_number. This is a condition-level memory test on a shared final ON week.",
       design="Disjoint and same numbers refer to GEO within-condition labels. Cross-time parent culture matching is undocumented. Number permutations reuse the same libraries, and source folds reuse this one experiment.",
       target="Continuous minus intermittent. W2 and W4 have different final actions in the two arms. At W3 both arms receive drug. C4 has only numbers 1,2. The all-available mean includes I4 number 3.",
       controls="A shared affine last-action map advances the difference by its linear part. The identity predicts carry; zero predicts equal arm endpoints. Neither fixed forecast uses target-week labels.",
       meaning="signed_source_retention is the pooled projection coefficient on the starting contrast. scalar_span_oracle_residual_rmse fits one unconstrained scalar after seeing target contrasts and is a descriptive floor. A common endpoint forecast for both W3 arms has best possible equal-arm RMSE half the contrast RMS for the chosen profiles.",
       reliability="Within-week cross products use distinct replicate numbers in each arm; a positive product measures same-condition repeatability. Cross-validated retention divides the cross-week, disjoint-number product by the within-source product only when positive. Small denominators can make ratios unstable.",
       results={})
    archive=dict(gene_id=genes,gene_symbol=symbols,library_counts=d,columns=np.array([s["count_column"] for s in samples]))
    unit=[]
    for scale,factor in (("log_per10k",1e4),("log_cpm",1e6)):
        y=np.log1p(counts*(factor/d[:,None]))
        for t,byrep in vecs.items():
            for rep,v in byrep.items():
                archive[f"{scale}_W{t}_rep{rep}_contrast"]=v@y
        panels_out={}
        for name,cols in panels.items():
            a=y[:,cols]
            a=a-a.mean(0)
            gram=(a@a.T)/len(cols)
            inner=lambda u,v:float((u@gram)@v)
            repeat={}
            for t,byrep in vecs.items():
                within=[inner(v,w) for i,v in byrep.items() for j,w in byrep.items() if j>i]
                energy=np.mean([inner(v,v) for v in byrep.values()])
                repeat[t]=dict(pairs=len(within),replicate_energy=float(energy),cross_product=float(np.mean(within)),
                               normalized_cross_product=float(np.mean(within)/energy) if energy>0 else None)
            panel_result={"within_week":repeat}
            for (t,s),rows in queries.items():
                group=defaultdict(list)
                for label,nums,u,v in rows:
                    stats=(inner(u,u),inner(v,v),inner(u,v))
                    group[label].append(stats)
                    unit.append((scale,name,t,s,label,*[",".join(map(str,ns)) for ns in nums],*stats))
                scores={label:dict(units=len(values),**metrics(*np.mean(values,axis=0),same_action=s==3))
                        for label,values in group.items()}
                cross=np.mean(group["single_same_number_within_arm_pair_disjoint_weeks"],axis=0)[2]
                vx,vy=repeat[t]["cross_product"],repeat[s]["cross_product"]
                scores["independent_number_products"]=dict(cross_week=float(cross),source_within_product=vx,
                    target_within_product=vy,cross_validated_retention=float(cross/vx) if vx>0 else None,
                    corrected_cosine=float(cross/np.sqrt(vx*vy)) if min(vx,vy)>0 else None)
                panel_result[f"W{t}_to_W{s}"]=scores
            panels_out[name]=panel_result
            if scale=="log_per10k":
                archive[name+"_rows"]=cols
        report["results"][scale]=panels_out
    args.out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(unit,columns=["scale","panel","source_week","target_week","group","source_C_numbers","source_I_numbers",
             "target_C_numbers","target_I_numbers","source_mean_square","target_mean_square","cross_product"]).to_csv(args.out/"contrast_units.tsv.gz",sep="\t",index=False)
    np.savez_compressed(args.out/"truth.npz",**archive)
    (args.out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ("counts","matrix","strict","out"):
        ap.add_argument("--"+name,type=Path,required=True)
    main(ap.parse_args())
