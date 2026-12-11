"""WM989: recovered clone RNA at one cut and real 28-day sister-population endpoints."""
import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse


def fingerprint(path):
    h=sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda:fp.read(1<<20),b""):
            h.update(chunk)
    return h.hexdigest()


def unit_weights(labels):
    rev,n=np.unique(labels,return_inverse=True,return_counts=True)[1:]
    return 1/(len(n)*n[rev])


def fit(x,y,w,save,key,center=True):
    w=w/w.sum()
    xm,ym=(w@x,w@y) if center else (np.zeros(x.shape[1]),np.zeros(y.shape[1]))
    sc=np.sqrt(w@(x-xm)**2)
    sc[sc<1e-7]=1.
    sc*=np.sqrt(x.shape[1])
    a=(x-xm)/sc
    coeff=np.linalg.solve(a.T@(w[:,None]*a)+.1*np.eye(a.shape[1]),a.T@(w[:,None]*(y-ym)))
    for label,v in (("x",xm),("y",ym),("scale",sc),("coef",coeff)):
        save[key+"_"+label]=v
    return lambda v:ym+(v-xm)/sc@coeff


def axes(g,cut_residual,train,w,pairs,save):
    C=cut_residual[train].T@(w[:,None]*cut_residual[train])
    ridge=max(.1*np.trace(C)/len(C),1e-8)
    ev,V=np.linalg.eigh(C+ridge*np.eye(len(C)))
    inv=(V/np.sqrt(ev))@V.T
    geometry=inv@C@C@inv
    geometry/=max(np.trace(geometry),1e-12)
    future=np.zeros_like(C)
    for k,(s,a,b) in pairs.items():
        u=np.flatnonzero(np.isin(s,train))
        if len(u)<2:
            continue
        x,y=g[s[u]],g[a[u]]-g[b[u]]
        x,y=x-x.mean(0),y-y.mean(0)
        cov=x.T@y/len(x)
        fut=inv@cov
        future+=fut@fut.T
        save["constraint_sources_"+k]=s[u]
        save["constraint_targets_"+k]=np.column_stack((a[u],b[u]))
    future/=max(np.trace(future),1e-12)
    save.update(within_prefix_covariance=C,whitening=inv,static_metric=geometry,future_metric=future)
    result={}
    for label,mat in (("plain",geometry),("branch",geometry+future)):
        _,Q=np.linalg.eigh(mat)
        # QR preserves the selected predictive span in original RNA units.
        # Orient it along projected source variance so diagonal dynamics do not depend on QR ordering.
        U=np.linalg.qr(inv@Q[:,-4:])[0]
        _,R=np.linalg.eigh(U.T@C@U)
        P=U@R[:,::-1]
        P*=np.where(P[np.abs(P).argmax(0),np.arange(4)]<0,-1,1)
        save[label+"_basis"]=P
        result[label]=P
    return result


def advance(z,rho,b,t):
    """Continuous affine map at t days with exact composition, including rho=1."""
    logr=np.log(rho)
    factor=np.full_like(rho,t/28.)
    np.divide(np.expm1(t/28.*logr),np.expm1(logr),out=factor,where=logr!=0)
    return np.exp(t/28.*logr)*z+factor*b


def one_fold(fold,counts,genes,lib,clone,cell_n,split,routes,source,edges,pairs,out):
    train=source[split[source]!=fold]
    test=source[split[source]==fold]
    w=unit_weights(clone[train])
    abundance=np.asarray(counts[train].T@w).ravel()
    ordered=np.argsort(-abundance,kind="stable")[:80]
    if len(ordered)!=80 or abundance[ordered[-1]]<=0:
        raise ValueError("Need 80 positive-abundance genes in training cut libraries")
    vals=counts[:,ordered].toarray()
    A,B,G=vals[:,:16:2],vals[:,1:16:2],vals[:,16:]
    source_means={}
    residual=np.zeros_like(vals)
    donor=np.full(len(lib),-1,int)
    for p in routes:
        sel=train[lib[train]==p]
        if not len(sel):
            continue
        source_means[p]=vals[sel].mean(0)
        idx=source[lib[source]==p]
        residual[idx]=vals[idx]-source_means[p]
        same=sorted(test[lib[test]==p],key=lambda i:sha256(clone[i].encode()).digest())
        if len(same)>1:
            donor[same]=np.roll(same,1)
    test=test[np.isin(lib[test],list(source_means))]
    anchor=np.array([source_means[p] for p in lib[test]]).reshape(-1,80)
    save=dict(fold=fold,train_source=train,test_source=test,donor=donor[test],abundance_order=ordered,
              genes_A=genes[ordered[:16:2]],genes_B=genes[ordered[1:16:2]],genes_target=genes[ordered[16:]],
              clone=clone[test],first=lib[test],n_cells_cut=cell_n[test],observed_A=A[test],observed_B=B[test],
              measured_cut_G=G[test],train_global_clones=np.unique(clone[split!=fold]),
              test_global_clones=np.unique(clone[split==fold]))
    assert not set(save["train_global_clones"])&set(save["test_global_clones"])
    for p,mean in source_means.items():
        save["prefix_mean_"+p]=mean
    RA,RB,RG=residual[:,:16:2],residual[:,1:16:2],residual[:,16:]
    proj=axes(G,RG,train,w,pairs,save)
    predict_B=fit(RA[train],RB[train],w,save,"B_given_A",False)
    innovations=RB-predict_B(RA)
    routes28=[r for items in routes.values() for r in items]
    estimates={}
    position={int(k):i for i,k in enumerate(test)}
    def indices(s):
        return np.array([position[int(x)] for x in s],int)
    for tag,P in proj.items():
        za=fit(RA[train],RG[train]@P,w,save,tag+"_gain_A",False)
        zb=fit(innovations[train],RG[train]@P-za(RA[train]),w,save,tag+"_gain_B",False)
        prior=anchor[:,16:]@P
        for k in set(lib[test]):
            same=prior[lib[test]==k]
            np.testing.assert_array_equal(same,np.broadcast_to(same[0],same.shape))
        ownA=prior+za(RA[test])
        ownAB=ownA+zb(innovations[test])
        swap=np.full_like(ownA,np.nan)
        swapA=np.full_like(ownA,np.nan)
        valid=donor[test]>=0
        swap[valid]=ownA[valid]+zb(innovations[donor[test[valid]]])
        swapA[valid]=prior[valid]+za(RA[donor[test[valid]]])
        states={"0":prior,"A":ownA,"AB":ownAB,"swap_A":swapA,"swap_B":swap}
        for name,z0 in states.items():
            save[tag+"_"+name+"_cut_z"]=z0
            save[tag+"_"+name+"_cut_rna"]=anchor[:,16:]+(z0-prior)@P.T
        # Common suffix relaxation is fitted to within-route clone variation.
        stats={}
        for r,(s,e) in edges.items():
            use=split[s]!=fold
            if use.sum()<2:
                continue
            x,y=G[s[use]]@P,G[e[use]]@P
            mu,nu=x.mean(0),y.mean(0)
            stats[r]=(mu,nu,np.mean((x-mu)*(y-nu),0),np.mean((x-mu)**2,0))
        slopes={}
        for suffix in sorted({r.split("to")[1] for r in stats}):
            match=[v for r,v in stats.items() if r.split("to")[1]==suffix]
            cov,var=np.mean([v[2:] for v in match],axis=0)
            penalty=max(.1*np.mean(var),1e-7)
            slopes[suffix]=np.clip((cov+penalty*np.exp(-1))/(var+penalty),np.exp(-4),1.)
            save[tag+"_rho_"+suffix]=slopes[suffix]
        for r,(mu,nu,_,_) in stats.items():
            s,e=edges[r]
            learn=split[s]!=fold
            use=np.isin(s,test)
            rows,ends=s[use],e[use]
            pos=indices(rows)
            rho=slopes[r.split("to")[1]]
            bias=nu-rho*mu
            endpoint=G[e[learn]].mean(0)
            save[tag+"_"+r+"_shift"]=bias
            save[tag+"_"+r+"_target_z"]=nu
            save[tag+"_"+r+"_target_rna"]=endpoint
            for name,z0 in states.items():
                z=z0[pos]
                half=advance(z,rho,bias,14.)
                terminal=advance(half,rho,bias,14.)
                np.testing.assert_allclose(terminal,advance(z,rho,bias,28.),equal_nan=True,atol=1e-10)
                prediction=endpoint+(terminal-nu)@P.T
                key=tag+"_"+name
                cut_rna=save[key+"_cut_rna"][pos]
                estimates[r,key]=(rows,prediction,prediction-cut_rna)
                save[r+"_"+key+"_day14_z"]=half
                save[r+"_"+key+"_end_z"]=terminal
    for r in routes28:
        s,e=edges[r]
        learn=split[s]!=fold
        save[r+"_train_rows"]=np.column_stack((s[learn],e[learn]))
        if learn.sum()<2:
            continue
        use=np.isin(s,test)
        rows,ends=s[use],e[use]
        save[r+"_test_rows"]=np.column_stack((rows,ends))
        save[r+"_truth"]=G[ends];save[r+"_change"]=G[ends]-G[rows]
        both=np.column_stack((G[e[learn]],G[e[learn]]-G[s[learn]]))
        const=np.broadcast_to(both.mean(0),(len(rows),both.shape[1]))
        estimates[r,"common"]=(rows,*np.hsplit(const,2))
        estimates[r,"zero_change"]=(rows,np.full_like(G[ends],np.nan),np.zeros_like(G[rows]))
        for name,features_ in (("A",A),("AB",vals[:,:16])):
            m=fit(features_[s[learn]],both,np.ones(learn.sum()),save,r+"_direct_"+name)
            estimates[r,"direct_"+name]=(rows,*np.hsplit(m(features_[rows]),2))
    losses=[]
    def loss(metric,ctx,method,ids,pred,truth):
        keep=np.isfinite(pred).all(1)
        for ident,v in zip(np.array(ids)[keep],((pred[keep]-truth[keep])**2).mean(1)):
            losses.append((fold,metric,ctx,method,str(ident),float(v)))
    for (r,method),(s,y,dy) in estimates.items():
        save[r+"_"+method+"_endpoint"]=y;save[r+"_"+method+"_change"]=dy
        loss("endpoint",r,method,clone[s],y,save[r+"_truth"])
        loss("change",r,method,clone[s],dy,save[r+"_change"])
    for key,(s,ea,eb) in pairs.items():
        a,b=key.split("__")
        tr=split[s]!=fold
        te=np.isin(s,test)
        save[key+"_paired_train"]=np.column_stack((s[tr],ea[tr],eb[tr]))
        save[key+"_paired_test"]=np.column_stack((s[te],ea[te],eb[te]))
        if tr.sum()<2 or not te.any():
            continue
        delta=G[ea]-G[eb]
        mean=delta[tr].mean(0)
        truth=delta[te]
        save[key+"_truth"]=truth;save[key+"_training_pair_mean"]=mean
        methods={"paired_common":np.broadcast_to(mean,truth.shape),"zero_contrast":np.zeros_like(truth)}
        for name,input_ in (("A",A),("AB",vals[:,:16])):
            f=fit(input_[s[tr]],delta[tr],np.ones(tr.sum()),save,key+"_paired_direct_"+name)
            methods["paired_direct_"+name]=f(input_[s[te]])
        for r,method in estimates:
            if r!=a or method=="zero_change" or (b,method) not in estimates:
                continue
            def value(lib_id):
                rows,pred,_=estimates[lib_id,method]
                ix={int(k):i for i,k in enumerate(rows)}
                return pred[[ix[int(k)] for k in s[te]]]
            methods[method]=value(a)-value(b)
        for method,v in methods.items():
            save[key+"_"+method+"_difference"]=v
            loss("branch",key,method,clone[s[te]],v,truth)
            for i,j in combinations(range(te.sum()),2):
                if np.isfinite(v[[i,j]]).all():
                    diff=(v[i]-v[j])-(truth[i]-truth[j])
                    for c in clone[s[te]][[i,j]]:
                        losses.append((fold,"clone_by_branch",key,method,str(c),float(np.mean(diff**2))))
    np.savez_compressed(out/f"fold_{fold}.npz",**save)
    return losses


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ("groups","counts","genes","routes","out"):
        ap.add_argument("--"+k,type=Path,required=True)
    args=ap.parse_args()
    routes=json.loads(args.routes.read_text())
    expected={"cis":{"cistocis","cistococl2","cistodabtram"},"cocl2":{"cocl2tocis","cocl2tococl2","cocl2todabtram"},
              "dabtram":{"dabtramtocis","dabtramtococl2"}}
    assert {k:set(v) for k,v in routes.items()}==expected
    df=pd.read_csv(args.groups,sep="\t",dtype={"library":str,"clone":str})
    lib,clone,cell_n=df.library.to_numpy(str),df.clone.to_numpy(str),df.n.to_numpy(int)
    genes=np.array(args.genes.read_text().splitlines())
    counts=sparse.load_npz(args.counts).tocsr().astype(float)
    assert counts.shape==(len(df),len(genes)) and not df.duplicated(["library","clone"]).any()
    total=np.asarray(counts.sum(1)).ravel()
    assert np.all(total>0) and np.all(counts.data>=0)
    counts=(sparse.diags(1e4/total)@counts).tocsr()
    counts.data=np.log1p(counts.data)
    eligible=cell_n>=2
    source=np.flatnonzero(np.isin(lib,list(routes))&eligible)
    raw_index={(k,c):i for i,(k,c) in enumerate(zip(lib,clone)) if eligible[i]}
    ordered=sorted(set(clone),key=lambda s:sha256(s.encode()).digest())
    splits={c:i%5 for i,c in enumerate(ordered)}
    split=np.array([splits[c] for c in clone])
    edges={};pairs={}
    for p,variants in routes.items():
        cut=source[lib[source]==p]
        for r in variants:
            s=np.array([i for i in cut if (r,clone[i]) in raw_index],int)
            edges[r]=(s,np.array([raw_index[r,clone[i]] for i in s],int))
        for a,b in combinations(variants,2):
            s=np.intersect1d(edges[a][0],edges[b][0])
            pairs[a+"__"+b]=(s,np.array([raw_index[a,clone[i]] for i in s],int),
                              np.array([raw_index[b,clone[i]] for i in s],int))
    args.out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.out/"units.npz",library=lib,clone=clone,cell_count=cell_n,fold=split,source=source,
                        raw_gene_name=genes,eligible=eligible)
    records=[]
    for f in range(5):
        records.extend(one_fold(f,counts,genes,lib,clone,cell_n,split,routes,source,edges,pairs,args.out))
    data=pd.DataFrame(records,columns=["fold","metric","route","method","clone","mse"])
    data.to_csv(args.out/"unit_losses.csv",index=False)
    report={"gene_unit":"log1p(CP10k), one clone-library pseudobulk",
            "information":"0 uses prefix only. A and B are measured at the same recovered cut. No untreated clone baseline or measured 14-day intermediate. All output genes exclude A and B.",
            "sample":"Retrospectively extracted detectable lineages. Cell counts >=2 at each required node, one parent and one biological library per route. No outcome imputation.",
            "field":"One shared suffix-specific diagonal relaxation rate; route-specific training mean forcing and centered RNA readout. Time is days after the observed first-round cut.",
            "sha256":{k:fingerprint(getattr(args,k)) for k in ("groups","counts","genes","routes")},
            "script_sha256":fingerprint(Path(__file__)),"global_clones":len(splits),"folds":5,
            "supported_triplets":{k:len(v[0]) for k,v in pairs.items()},"scores":{}}
    for (metric,method),frame in data.groupby(["metric","method"]):
        units=frame.groupby(["route","clone"]).mse.mean()
        per=units.groupby("route").mean()
        report["scores"].setdefault(metric,{})[method]=dict(
            equal_clone_rmse=float(np.sqrt(units.groupby("clone").mean().mean())),
            equal_route_rmse=float(np.sqrt(per.mean())),by_route_rmse={k:float(np.sqrt(v)) for k,v in per.items()},
            clones=frame.clone.nunique(),clone_routes=len(units),routes=len(per))
    # Compare the own AB and swap on exactly the same clone/routes, including sparse held folds.
    report["matched_swap"]={}
    for metric in ("endpoint","change","branch","clone_by_branch"):
        g=data[data.metric==metric]
        for tag in ("plain","branch"):
            table=g[g.method.isin([tag+"_AB",tag+"_swap_B"])].pivot_table(index=["fold","route","clone"],columns="method",values="mse")
            if len(table.columns)!=2:
                continue
            table=table.dropna()
            rmse=np.sqrt(table.groupby("clone").mean().mean())
            report["matched_swap"].setdefault(metric,{})[tag]=dict(clone_routes=len(table),
                equal_clone_rmse={k:float(v) for k,v in rmse.items()})
    report["branch_gain_vs_paired_training_mean"]={}
    frame=data[data.metric=="branch"].pivot_table(index=["fold","route","clone"],columns="method",values="mse")
    for method in frame:
        if method=="paired_common":
            continue
        both=frame[[method,"paired_common"]].dropna()
        if len(both):
            losses=both.groupby("clone").mean().mean()
            report["branch_gain_vs_paired_training_mean"][method]=dict(clone_routes=len(both),
                relative_mse_reduction=float(1-losses[method]/losses["paired_common"]) if losses["paired_common"]>0 else None)
    (args.out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
