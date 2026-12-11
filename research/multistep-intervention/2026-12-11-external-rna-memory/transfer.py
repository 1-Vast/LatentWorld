"""Test frozen WM989 RNA subspaces on the two numbered A375 72h/144h population series."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd


WORKBOOK="5ec2d9ded179e501a194376b39110e3ccf01dd6457d26c42b0c8c60f14239e01"
CONDS=("NC","IBET726","IBET726W","726_Oxa")
END=("withdraw","switch")


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def read_a375(p):
    cols=np.array([[f"S{n}_A375_{c}" for c in CONDS] for n in (1,2)])
    if p.suffix.lower()==".npz":
        with np.load(p,allow_pickle=False) as v:
            assert str(v["workbook_sha256"])==WORKBOOK
            np.testing.assert_array_equal(v["column"],cols)
            genes=v["gene"].astype(str);y=v["tpm"].astype(float)
    else:
        assert digest(p)==WORKBOOK
        tab=pd.read_excel(p).set_index("gene")
        assert set(tab.columns)==set(cols.flatten())
        genes=tab.index.to_numpy(str)
        y=np.stack([tab[list(row)].to_numpy(float).T for row in cols])
    assert y.shape==(2,4,62710) and len(genes)==y.shape[-1]
    assert np.isfinite(y).all() and (y>=0).all()
    return genes,y


def stable(s):
    return re.sub(r"\.\d+$","",str(s))


def mapped_genes(path,target):
    frame=pd.read_csv(path,sep="\t",dtype=str,keep_default_na=False)
    choices=(("gene_symbol","gene_id"),("symbol","ensembl_gene_id"),("Symbol","EnsemblGeneID"),
             ("Gene name","Gene stable ID"),("gene_name","gene_id"),("symbol","ensembl_id"),
             ("gene_symbol","ensembl_gene_id"),("Approved symbol","Ensembl gene ID"))
    cols=next(((a,b) for a,b in choices if a in frame and b in frame),None)
    if cols is None:
        raise ValueError("Need a human Symbol/Ensembl ID TSV. Existing headers: "+str(list(frame.columns)[:15]))
    pairs=frame[list(cols)].copy()
    pairs.columns=["symbol","id"]
    pairs["symbol"]=pairs.symbol.str.strip()
    pairs["id"]=pairs.id.str.strip().map(stable)
    pairs=pairs[pairs.id.str.fullmatch(r"ENSG\d+") & pairs.symbol.ne("")].drop_duplicates()
    pairs=pairs[~pairs.duplicated("symbol",keep=False)&~pairs.duplicated("id",keep=False)]
    ids=[stable(g) for g in target];freq=Counter(ids)
    loc={g:i for i,g in enumerate(ids) if freq[g]==1}
    return {r.symbol:(r.id,loc[r.id]) for r in pairs.itertuples() if r.id in loc}


def overlap(names,mapping):
    keep=np.array([i for i,g in enumerate(names) if str(g) in mapping],int)
    return keep,np.array([mapping[str(names[i])][1] for i in keep],int)


def orth(matrix):
    if not matrix.size:
        return np.empty((matrix.shape[0],0))
    u,s,_=np.linalg.svd(matrix,full_matrices=False)
    return u[:,s>max(s[0],1.)*1e-9]


def all_bases(f,keep,k):
    M=orth(f["mean_basis"][keep])
    rng=np.random.default_rng(75031+k)
    random=rng.normal(size=(len(keep),7))
    r4=orth(random[:,:4]-M@(M.T@random[:,:4]))
    return {"rank0":np.empty((len(keep),0)),"mean3":M,"plain7":orth(f["plain_decoder"][keep]),
            "branch7":orth(f["branch_decoder"][keep]),"random7":orth(random),
            "mean3_random4":np.column_stack((M,r4))}


def retention(caldelta,kind):
    n=len(caldelta)
    if kind=="isotropic":
        return .5*np.eye(n)
    norm=np.linalg.norm(caldelta)
    if norm<1e-10:
        return np.eye(n)
    u=caldelta/norm
    return np.eye(n)-.5*np.outer(u,u)


def advance(z,H,start,end,t):
    # Positive symmetric 72h linear map with shift chosen to send calibration start to end.
    if not len(z):
        return z.copy()
    ev,V=np.linalg.eigh(H)
    d=t/72.
    factor=np.full_like(ev,d)
    use=np.abs(ev-1)>1e-10
    factor[use]=np.expm1(d*np.log(ev[use]))/(ev[use]-1)
    shift=end-start@H
    return ((z@V)*ev**d+(shift@V)*factor)@V.T


def scalar_innovation(test,cal):
    # One calibration trajectory cannot identify a general panel-to-RNA gain.
    if not len(cal):
        return None
    return float((test-cal)@cal/(1.1*(cal@cal)+1e-8*len(cal)))


def evaluate_fold(f,k,mapping,genes,y,scale,out,rows,oracle_rows):
    names=f["targets"].astype(str)
    keep,ig=overlap(names,mapping)
    A=f["panel_A"].astype(str);B=f["panel_B"].astype(str)
    ka,ia=overlap(A,mapping);kb,ib=overlap(B,mapping)
    assert not set(ig)&(set(ia)|set(ib)) and not set(ia)&set(ib)
    cover=dict(score_genes=len(ig),score_requested=len(names),marker_A=len(ia),marker_B=len(ib),
               marker_requested=[len(A),len(B)],missing_scores=[g for g in names if g not in mapping],
               missing_markers=[g for g in np.r_[A,B] if g not in mapping])
    if not len(ig):
        return cover
    x=y[:,:,ig]
    markers={"A":y[:,:,ia],"AB":y[:,:,np.r_[ia,ib]]}
    bases=all_bases(f,keep,k)
    archive=dict(score_symbols=names[keep],score_ensembl=genes[ig],score_wm_indices=keep,
                 panel_A=A[ka],panel_B=B[kb],A_ensembl=genes[ia],B_ensembl=genes[ib],conditions=np.array(CONDS),
                 rna=x,marker_A=markers["A"],marker_AB=markers["AB"])
    cover["rank"]={key:D.shape[1] for key,D in bases.items()}
    errpool={}
    def save_prediction(rep,regime,name,cut,ends):
        key=f"rep{rep+1}_{regime}_{name}"
        archive[key+"_cut"]=cut;archive[key+"_end"]=ends
        actual=x[rep]
        contrast=ends[1]-ends[0]
        branch=actual[3]-actual[2]
        errpool[rep,regime,name]=contrast-branch
        def add(metric,pred,true):
            rows.append((k,scale,regime,name,metric,rep+1,float(np.mean((pred-true)**2))))
        for a,label in enumerate(END):
            add("endpoint_"+label,ends[a],actual[a+2])
            add("change_"+label,ends[a]-cut,actual[a+2]-actual[1])
        add("cut",cut,actual[1]);add("branch",contrast,branch)
    for rep in (0,1):
        c=1-rep
        NC,cutcal=x[c,:2]
        endcal=x[c,2:]
        shift=cutcal-NC
        for direction,D in bases.items():
            archive[direction+"_D"]=D
            observed={"pre":x[rep,1]-x[rep,0],"branch":x[rep,3]-x[rep,2],
                      "change_withdraw":x[rep,2]-x[rep,1],"change_switch":x[rep,3]-x[rep,1],
                      "start_to_withdraw":x[rep,2]-x[rep,0],"start_to_switch":x[rep,3]-x[rep,0]}
            for metric,delta in observed.items():
                projection=(delta@D)@D.T
                archive[f"rep{rep+1}_oracle_{direction}_{metric}"]=projection
                oracle_rows.append((k,scale,direction,metric,rep+1,float(np.mean((delta-projection)**2)),float(np.mean(delta**2))))
        for regime,src in (("matched",rep),("exchanged_query_history",c)):
            # Keep endpoints of the query number held out in both cases. In exchanged mode
            # both query NC and query cut come from the other number; it is an identity sensitivity.
            nc=x[src,0];querycut=x[src,1]
            beta={n:scalar_innovation(m[src,1]-m[src,0],m[c,1]-m[c,0]) for n,m in markers.items()}
            archive[f"rep{rep+1}_{regime}_beta"]=np.array([np.nan if beta[k] is None else beta[k] for k in ("A","AB")])
            save_prediction(rep,regime,"endpoint_template",cutcal,endcal)
            save_prediction(rep,regime,"raw_increment",nc+shift,nc+endcal-NC)
            save_prediction(rep,regime,"freeze_origin",nc,np.stack((nc,nc)))
            save_prediction(rep,regime,"raw_restart",querycut,querycut+endcal-cutcal)
            for budget,b in beta.items():
                if b is not None:
                    # Same markers and full NC as the projected state update; no bottleneck.
                    save_prediction(rep,regime,"direct_"+budget,nc+(1+b)*shift,nc+(1+b)*(endcal-NC))
            for direction,D in bases.items():
                z0=(nc-NC)@D;zm=shift@D;zend=(endcal-NC)@D
                open_z=advance(z0,.5*np.eye(D.shape[1]),np.zeros_like(zm),zm,72.)
                np.testing.assert_allclose(open_z,zm+.5*z0,atol=1e-9)
                states={"open":open_z,"freeze_at_origin":z0,"full_restart":(querycut-NC)@D}
                for budget,b in beta.items():
                    if b is not None:
                        states["update_"+budget]=open_z+b*zm
                        # The only independent donor available here is the calibration number.
                        # Its calibrated panel innovation is identically zero.
                        states["swap_update_"+budget]=open_z.copy()
                for inf,z in states.items():
                    archive[f"rep{rep+1}_{regime}_{direction}_{inf}_zcut"]=z
                for field in ("isotropic","directional"):
                    H=np.array([retention(v-zm,field) for v in zend])
                    archive[f"cal{c+1}_{direction}_{field}_H"]=H
                    archive[f"cal{c+1}_{direction}_cut_z"]=zm
                    archive[f"cal{c+1}_{direction}_end_z"]=zend
                    for inf,z in states.items():
                        name=direction+"_"+field+"_"+inf
                        mid=np.array([advance(z,h,zm,v,36.) for h,v in zip(H,zend)])
                        end=np.array([advance(m,h,zm,v,36.) for m,h,v in zip(mid,H,zend)])
                        compiled=zend+np.array([(z-zm)@h for h in H])
                        np.testing.assert_allclose(end,compiled,atol=1e-9)
                        archive[f"rep{rep+1}_{regime}_{name}_half_z"]=mid
                        archive[f"rep{rep+1}_{regime}_{name}_end_z"]=end
                        save_prediction(rep,regime,name,NC+z@D.T,NC+end@D.T)
                        # Strong full-dimensional template offset is a separate reference.
                        # Its action-specific endpoint offset is explicitly not the shared decoder.
                        save_prediction(rep,regime,name+"_template_offset",cutcal+(z-zm)@D.T,
                                        endcal+(end-zend)@D.T)
                        if field=="isotropic":
                            np.testing.assert_allclose((end[1]-end[0])@D.T,(zend[1]-zend[0])@D.T,atol=1e-9)
    for regime,name in {(p,n) for _,p,n in errpool}:
        dd=errpool[0,regime,name]-errpool[1,regime,name]
        rows.append((k,scale,regime,name,"number_by_branch",0,float(np.mean(dd**2))))
    np.savez_compressed(out/f"fold_{k}.npz",**archive)
    return cover


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ("strict","a375","gene-map","out"):
        ap.add_argument("--"+k,type=Path,required=True)
    a=ap.parse_args()
    genes,tpm=read_a375(a.a375)
    mapping=mapped_genes(a.gene_map,genes)
    files=sorted((a.strict/"seen").glob("fold_*.npz"))
    assert len(files)==5 and [p.stem for p in files]==[f"fold_{k}" for k in range(5)]
    a.out.mkdir(parents=True,exist_ok=True)
    rows=[];oracles=[];coverage={}
    for scale,y in (("log_per10k",np.log1p(1e4*tpm/tpm.sum(2,keepdims=True))),("log_TPM",np.log1p(tpm))):
        folder=a.out/scale;folder.mkdir(exist_ok=True)
        for k,file in enumerate(files):
            with np.load(file,allow_pickle=False) as ff:
                f={g:ff[g] for g in ("targets","panel_A","panel_B","mean_basis","plain_decoder","branch_decoder")}
            coverage[str(k)]=evaluate_fold(f,k,mapping,genes,y,scale,folder,rows,oracles)
    df=pd.DataFrame(rows,columns=["wm_fold","scale","identity","method","metric","test_number","mse"])
    df.to_csv(a.out/"losses.csv",index=False)
    oracle=pd.DataFrame(oracles,columns=["wm_fold","scale","basis","metric","number","projection_mse","unprojected_energy"])
    oracle.to_csv(a.out/"oracle.csv",index=False)
    summary=dict(source_fold_sha256=[digest(f) for f in files],target_sha256=digest(a.a375),
                 target_workbook_sha256=WORKBOOK,gene_map_sha256=digest(a.gene_map),script_sha256=digest(Path(__file__)),
                 coverage=coverage,source_axes="Source subspaces restricted to uniquely mapped genes, orthonormalized without using any A375 expression values. Source fold is sensitivity, not a new A375 repeat.",
                 calibration="The other A375 number supplies complete NC, IBET726 72h and both 144h endpoints. New drug parameters cannot be inferred from the WM989 drugs. Each retained geometry uses the same target-only offsets and predefined 72h dynamics.",
                 markers="8/16 are maximum counts. A rank-one 1/1.1-shrunk calibration trajectory correction is inferred from baseline-subtracted marker changes. With two numbered series the only donor swap has exactly zero innovation. Full restart uses extra genes.",
                 geometry_only="oracle.csv uses the measured target response only after fixing the source subspace. This target-label-free fitting procedure yields a post-hoc approximation bound, not a zero-shot prediction.",
                 time="DMSO is a reference with unreported collection time; the first phase uses nominal 72h of exposure. Only cut-to-end 72h is timed on both true routes. The 36h midpoint is unmeasured.",
                 pairing="Matched uses same-number NC/cut for query and opposite-number calibration for labels. Exchanged uses the calibrating number's NC and cut as the input paired with the query endpoints. The two numbered bulk sets have no established same-culture sampling. Number-by-branch is a single dependent double difference from mirrored calibration.",
                 interpretation="With a shared isotropic slope the predicted branch contrast cannot depend on cut state. Directional slope uses only the direction of each calibration suffix displacement, retains 0.5 along and 1 orthogonally. Compiling the two affine steps as a direct map gives exactly the same prediction.",
                 aggregate="RMSE pools MSE equally across the two numbers and nonempty WM source folds. Each fold can cover a different subset of source genes. log_per10k is primary; log_TPM is unit sensitivity.")
    if len(df):
        macro=np.sqrt(df.groupby(["scale","identity","method","metric"]).mse.mean()).rename("rmse").reset_index()
        macro.to_csv(a.out/"scores.csv",index=False)
        oo=oracle.groupby(["scale","basis","metric"])[["projection_mse","unprojected_energy"]].mean()
        oo["residual_rmse"]=np.sqrt(oo.projection_mse);oo["retained_fraction"]=1-oo.projection_mse/oo.unprojected_energy.replace(0,np.nan)
        oo.reset_index().to_csv(a.out/"oracle_scores.csv",index=False)
        selected=["endpoint_template","raw_increment","direct_A","direct_AB","branch7_directional_open",
                  "branch7_directional_update_AB","branch7_isotropic_update_AB","branch7_directional_update_AB_template_offset",
                  "branch7_directional_swap_update_AB","branch7_directional_full_restart","mean3_directional_update_AB",
                  "plain7_directional_update_AB","random7_directional_update_AB","mean3_random4_directional_update_AB","rank0_directional_open"]
        main=macro[(macro.scale=="log_per10k")&(macro.identity=="matched")&macro.method.isin(selected)]
        summary["primary_scores"]={m:dict(zip(g.metric,g.rmse)) for m,g in main.groupby("method")}
        primary=oo.loc["log_per10k"]
        summary["oracle_primary"]={name:{metric:float(v) for metric,v in sub.residual_rmse.items()} for name,sub in
                                   ((name,primary.loc[name]) for name in primary.index.get_level_values(0).unique())}
    (a.out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
