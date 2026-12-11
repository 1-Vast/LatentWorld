"""Independent A375 replay of source subspaces, target-calibrated queries and both ID assignments."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd


def same(a,b):
    np.testing.assert_allclose(a,b,rtol=2e-8,atol=2e-9,equal_nan=True)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def source_data(args,ref):
    assert digest(args.a375)==ref["target_sha256"] and digest(args.gene_map)==ref["gene_map_sha256"]
    cols=[[f"S{i}_A375_{s}" for s in ("NC","IBET726","IBET726W","726_Oxa")] for i in (1,2)]
    if args.a375.suffix.lower()==".npz":
        with np.load(args.a375,allow_pickle=False) as d:
            np.testing.assert_array_equal(d["column"],cols)
            assert str(d["workbook_sha256"])==ref["target_workbook_sha256"]
            ids=d["gene"].astype(str); tpm=d["tpm"].astype(float)
    else:
        table=pd.read_excel(args.a375).set_index("gene")
        ids=table.index.to_numpy(str);tpm=table[np.ravel(cols)].to_numpy(float).T.reshape(2,4,-1)
        assert digest(args.a375)==ref["target_workbook_sha256"]
    assert tpm.shape==(2,4,62710)
    tab=pd.read_csv(args.gene_map,sep="\t",dtype=str,keep_default_na=False)
    names=(("gene_symbol","gene_id"),("symbol","ensembl_gene_id"),("Symbol","EnsemblGeneID"),
           ("Gene name","Gene stable ID"),("gene_name","gene_id"),("symbol","ensembl_id"),
           ("gene_symbol","ensembl_gene_id"),("Approved symbol","Ensembl gene ID"))
    col1,col2=next((a,b) for a,b in names if a in tab and b in tab)
    pairs=set()
    for sym,id_ in zip(tab[col1],tab[col2]):
        sym=sym.strip();id_=re.sub(r"\.\d+$","",id_.strip())
        if sym and re.fullmatch(r"ENSG\d+",id_):
            pairs.add((sym,id_))
    ns,ni=Counter(s for s,i in pairs),Counter(i for s,i in pairs)
    simple=[re.sub(r"\.\d+$","",i) for i in ids]
    counts=Counter(simple)
    idx={g:i for i,g in enumerate(simple) if counts[g]==1}
    mp={s:idx[i] for s,i in pairs if ns[s]==1 and ni[i]==1 and i in idx}
    return tpm,ids,mp


def projector(x):
    if not x.size:
        return np.zeros((x.shape[0],x.shape[0]))
    u,s,_=np.linalg.svd(x,full_matrices=False)
    ok=s>1e-9*max(1,s[0])
    return u[:,ok]@u[:,ok].T


def verify_bases(src,f,k,idx):
    U=src["mean_basis"][idx]
    R=np.random.default_rng(75031+k).normal(size=(len(idx),7))
    P=projector(U)
    residual=(np.eye(len(idx))-P)@R[:,:4]
    scope={"rank0":np.zeros_like(P),"mean3":P,"plain7":projector(src["plain_decoder"][idx]),
           "branch7":projector(src["branch_decoder"][idx]),"random7":projector(R),
           "mean3_random4":P+projector(residual)}
    for name,pr in scope.items():
        D=f[name+"_D"]
        same(D@D.T,pr);same(D.T@D,np.eye(D.shape[1]))
    return scope


def replays(cal,current_nc,cut_for_restart,panel_cal,panel_q,f,prefix,cal_number,scope):
    # The query endpoints are deliberately absent from this interface.
    # Full query-cut scoring genes enter the explicit full restart only.
    x0,x1=cal[:2];ee=cal[2:];move=x1-x0
    results={"endpoint_template":(x1,ee),"raw_increment":(current_nc+move,current_nc+(ee-x0)),
             "raw_restart":(cut_for_restart,cut_for_restart+(ee-x1)),
             "freeze_origin":(current_nc,np.tile(current_nc,(2,1)))}
    betas={}
    for key in ("A","AB"):
        a,b=panel_cal[key],panel_q[key]
        if len(a):
            betas[key]=float(np.dot(b-a,a)/(1.1*np.dot(a,a)+1e-8*len(a)))
            scale=1+betas[key]
            results["direct_"+key]=current_nc+scale*move,current_nc+scale*(ee-x0)
    same(f[prefix+"_beta"],[betas.get("A",np.nan),betas.get("AB",np.nan)])
    for tag in scope:
        D=f[tag+"_D"]
        start=(current_nc-x0)@D;mid=move@D;ends=(ee-x0)@D
        same(f[f"cal{cal_number}_{tag}_cut_z"],mid);same(f[f"cal{cal_number}_{tag}_end_z"],ends)
        pri=mid+.5*start
        states={"open":pri,"freeze_at_origin":start,"full_restart":(cut_for_restart-x0)@D}
        for key,b in betas.items():
            states["update_"+key]=pri+b*mid
            states["swap_update_"+key]=pri
        for info,z in states.items():
            same(f[prefix+"_"+tag+"_"+info+"_zcut"],z)
        I=np.eye(D.shape[1])
        for field in ("directional","isotropic"):
            mats,roots=[],[]
            for target in ends:
                v=target-mid
                axis=np.outer(v,v)/(v@v) if np.linalg.norm(v)>=1e-10 else np.zeros_like(I)
                E=I if field=="isotropic" else axis
                mats.append(I-.5*E);roots.append(I+(np.sqrt(.5)-1)*E)
            same(f[f"cal{cal_number}_{tag}_{field}_H"],mats)
            for info,z in states.items():
                name="_".join((tag,field,info))
                terminal=[];halves=[]
                for M,R,en in zip(mats,roots,ends):
                    b=en-mid@M
                    # Square root of an affine 72 h map. (I+R) is nonsingular.
                    half_shift=np.linalg.solve(I+R,b)
                    h=z@R+half_shift
                    out=h@R+half_shift
                    same(out,z@M+b)
                    halves.append(h);terminal.append(out)
                zz=np.array(terminal)
                same(f[prefix+"_"+name+"_half_z"],halves);same(f[prefix+"_"+name+"_end_z"],zz)
                results[name]=x0+z@D.T,x0+zz@D.T
                results[name+"_template_offset"]=x1+(z-mid)@D.T,ee+(zz-ends)@D.T
                if field=="isotropic":
                    same((zz[1]-zz[0])@D.T,(ends[1]-ends[0])@D.T)
    return results


def audit_fold(src,f,ref,k,scale,y,ids,mp,records,oracles):
    keep=np.array([i for i,s in enumerate(src["targets"]) if s in mp],int)
    np.testing.assert_array_equal(keep,f["score_wm_indices"])
    cov=ref["coverage"][str(k)]
    assert len(keep)==cov["score_genes"]
    indices={}
    for lab,key in (("G","targets"),("A","panel_A"),("B","panel_B")):
        symbols=[s for s in src[key] if s in mp]
        np.testing.assert_array_equal(symbols,f["score_symbols" if lab=="G" else "panel_"+lab])
        indices[lab]=np.array([mp[s] for s in symbols],int)
        np.testing.assert_array_equal(ids[indices[lab]],f["score_ensembl" if lab=="G" else lab+"_ensembl"])
    assert not set(indices["G"]) & (set(indices["A"])|set(indices["B"]))
    assert not set(indices["A"])&set(indices["B"])
    x=y[:,:,indices["G"]]
    marker={"A":y[:,:,indices["A"]],"AB":y[:,:,np.r_[indices["A"],indices["B"]]]}
    same(x,f["rna"])
    for key,m in marker.items():
        same(m,f["marker_"+key])
    scope=verify_bases(src,f,k,keep)
    branch={}
    for test,cal in ((0,1),(1,0)):
        truth=x[test]
        real=truth[3]-truth[2]
        diffs={s:truth[i]-truth[j] for s,i,j in (("pre",1,0),("branch",3,2),("change_withdraw",2,1),
                      ("change_switch",3,1),("start_to_withdraw",2,0),("start_to_switch",3,0))}
        for name,P in scope.items():
            for metric,v in diffs.items():
                after=P@v
                same(after,f[f"rep{test+1}_oracle_{name}_{metric}"])
                same(np.dot(v-after,after),0.)
                oracles.append((k,scale,name,metric,test+1,float(np.mean((v-after)**2)),float(np.mean(v*v))))
        for ident,query in (("matched",test),("exchanged_query_history",cal)):
            prefix=f"rep{test+1}_{ident}"
            mc={name:m[cal,1]-m[cal,0] for name,m in marker.items()}
            mq={name:m[query,1]-m[query,0] for name,m in marker.items()}
            methods=replays(x[cal],x[query,0],x[query,1],mc,mq,f,prefix,cal+1,scope)
            for name,(cut,ends) in methods.items():
                same(f[prefix+"_"+name+"_cut"],cut);same(f[prefix+"_"+name+"_end"],ends)
                contrast=ends[1]-ends[0]
                residual=contrast-real;branch[ident,name,test]=residual
                errors={"cut":cut-truth[1],"branch":residual}
                for i,arm in enumerate(("withdraw","switch")):
                    errors["endpoint_"+arm]=ends[i]-truth[2+i]
                    errors["change_"+arm]=(ends[i]-cut)-(truth[2+i]-truth[1])
                for metric,v in errors.items():
                    records.append((k,scale,ident,name,metric,test+1,float(np.mean(v*v))))
    for ident,name in {(i,n) for i,n,_ in branch}:
        v=branch[ident,name,0]-branch[ident,name,1]
        records.append((k,scale,ident,name,"number_by_branch",0,float(np.mean(v*v))))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ("strict","a375","gene-map","run"):
        ap.add_argument("--"+key,type=Path,required=True)
    a=ap.parse_args()
    ref=json.loads((a.run/"summary.json").read_text())
    tpm,ids,mp=source_data(a,ref)
    records=[];oracles=[]
    for scale,Y in (("log_per10k",np.log1p(tpm*(10000/tpm.sum(axis=-1))[...,None])),("log_TPM",np.log1p(tpm))):
        for k in range(5):
            p=a.strict/"seen"/f"fold_{k}.npz"
            assert digest(p)==ref["source_fold_sha256"][k]
            with np.load(p,allow_pickle=False) as s:
                count=sum(str(g) in mp for g in s["targets"])
                assert count==ref["coverage"][str(k)]["score_genes"]
                if count:
                    with np.load(a.run/scale/f"fold_{k}.npz",allow_pickle=False) as payload:
                        audit_fold(s,dict(payload),ref,k,scale,Y,ids,mp,records,oracles)
    out={"source_sha256":digest(Path(__file__)),"target_sha256":ref["target_sha256"],
         "roles":"Measured target changes enter the source-subspace approximation oracle. Calibrated estimates use NC/cut and the two endpoints of the opposite A375 number. Swapping supplies that number's history as the query; donor innovation is zero. Full restart separately sees the query cut outcome genes.",
         "pairings":[{"test":t,"calibration":3-t,"same_number_history":t,"exchanged_history":3-t} for t in (1,2)],
         "oracle_rows":len(oracles),"forecast_error_rows":len(records)}
    if records:
        key=["wm_fold","scale","identity","method","metric","test_number"]
        table=pd.DataFrame(records,columns=key+["mse"]).set_index(key).sort_index()
        stored=pd.read_csv(a.run/"losses.csv").set_index(key).sort_index()
        pd.testing.assert_index_equal(table.index,stored.index);same(table.mse,stored.mse)
        scores=np.sqrt(table.groupby(["scale","identity","method","metric"]).mse.mean())
        exported=pd.read_csv(a.run/"scores.csv").set_index(["scale","identity","method","metric"]).sort_index().rmse
        pd.testing.assert_index_equal(scores.index,exported.index);same(scores,exported)
        main=scores.loc[("log_per10k","matched")]
        for method,row in ref["primary_scores"].items():
            for metric,value in row.items():
                same(main[method,metric],value)
        okey=["wm_fold","scale","basis","metric","number"]
        oracle=pd.DataFrame(oracles,columns=okey+["projection_mse","unprojected_energy"]).set_index(okey).sort_index()
        stored=pd.read_csv(a.run/"oracle.csv").set_index(okey).sort_index()
        pd.testing.assert_index_equal(oracle.index,stored.index);same(oracle,stored)
        om=np.sqrt(oracle.groupby(["scale","basis","metric"]).projection_mse.mean())
        for basis,row in ref["oracle_primary"].items():
            for metric,v in row.items():
                same(om["log_per10k",basis,metric],v)
        out["primary_branch_error"]={m:float(main[m,"branch"]) for m in
             ("endpoint_template","branch7_directional_open","branch7_isotropic_open","raw_increment")}
        out["cross_history_branch_error"]={m:float(scores["log_per10k","exchanged_query_history",m,"branch"])
                                          for m in out["primary_branch_error"]}
        out["posthoc_source_projection_branch_residual"]={b:float(om["log_per10k",b,"branch"]) for b in ref["oracle_primary"]}
    out["verified"]=bool(records)
    if not records:
        out["coverage"]="No overlapping target genes; input identities were checked but no predictions were verifiable."
    (a.run/"verification.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
