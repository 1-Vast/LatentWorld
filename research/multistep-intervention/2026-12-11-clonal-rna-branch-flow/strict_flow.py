"""WM989 with one RNA decoder, one transition per second action, and global route/clone holdout."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

import run_wm as wm
from verify_wm import raw_tables


def balanced_route(route):
    count=Counter(route)
    return np.array([1/(len(count)*count[r]) for r in route])


def design(first,second,m,levels,additive):
    a=np.column_stack([first==v for v in levels]).astype(float)
    b=np.column_stack([second==v for v in levels]).astype(float)
    blocks=[a,b]
    if not additive:
        blocks.append((a[:,:,None]*b[:,None,:]).reshape(len(a),len(levels)**2))
    if m is not None:
        for factor in (a,b):
            blocks.append((factor[:,:,None]*m[:,None,:]).reshape(len(a),len(levels)*m.shape[1]))
        blocks.append(m)
    return blocks


def fit_direct(blocks,y,w,save,key,alpha):
    parts=[];means=[];scales=[]
    for j,v in enumerate(blocks):
        mean=w@v
        sd=np.sqrt(w@(v-mean)**2);sd[sd<1e-7]=1.
        sd*=np.sqrt(len(blocks)*v.shape[1])
        parts.append((v-mean)/sd)
        save[key+f"_x{j}"]=mean;save[key+f"_s{j}"]=sd
        means.append(mean);scales.append(sd)
    x=np.column_stack(parts)
    mu=w@y
    gram=x.T@(w[:,None]*x)
    beta=np.linalg.solve(gram+alpha*np.eye(len(gram)),x.T@(w[:,None]*(y-mu)))
    save[key+"_coef"]=beta;save[key+"_bias"]=mu
    return lambda blocks:mu+np.column_stack([(v-m)/s for v,m,s in zip(blocks,means,scales)])@beta


def model(k,held,data,path,losses):
    lib,clones,genes,split,source,edges,triplets,counts=data
    tr=source[split[source]!=k];te=source[split[source]==k]
    w=wm.unit_weights(clones[tr])
    levels=sorted(set(lib[tr]))
    te=te[np.isin(lib[te],levels)]
    ix={r:i for i,r in enumerate(te)}
    train={route:e[split[e[:,0]]!=k] for route,e in edges.items() if route!=held}
    train={r:e for r,e in train.items() if len(e)>=2}
    limited={p:tuple(t.T) for p,t in triplets.items() if all(r in train for r in p.split("__"))}
    rs=np.concatenate([e[:,0] for e in train.values()])
    re=np.concatenate([e[:,1] for e in train.values()])
    rt=np.concatenate([np.full(len(e),r) for r,e in train.items()])
    assert held not in lib[re] and not set(clones[tr])&set(clones[te])
    # All axes, RNA intercepts, and regression labels below use allowed training rows only.
    ranking=np.argsort(-np.asarray(counts[tr].T@w).ravel(),kind="stable")[:80]
    vals=np.zeros((len(lib),len(ranking)))
    learn=np.unique(np.r_[tr,re])
    vals[learn]=counts[learn][:,ranking].toarray()
    vals[te,:16]=counts[te][:,ranking[:16]].toarray()
    G=vals[:,16:];A=vals[:,:16:2];B=vals[:,1:16:2]
    srcmu=np.zeros_like(vals)
    for p in levels:
        srcmu[lib==p]=vals[tr[lib[tr]==p]].mean(0)
    resid=vals-srcmu
    source_mu=np.stack([srcmu[tr[lib[tr]==p][0]] for p in levels])
    library_means=np.vstack((source_mu[:,16:],*[G[e[:,1]].mean(0) for e in train.values()]))
    mu=library_means.mean(0)
    _,sv,Vh=np.linalg.svd(library_means-mu,full_matrices=False)
    if len(sv)<3 or sv[2]<1e-9:
        raise ValueError("Fewer than three identifiable training library mean directions")
    M=Vh[:3].T
    donor=np.full(len(te),-1,int)
    for first in levels:
        loc=sorted(np.flatnonzero(lib[te]==first),key=lambda j:sha256(clones[te[j]].encode()).digest())
        if len(loc)>1:
            donor[loc]=np.roll(loc,1)
    suffix=np.array([r.split("to")[1] for r in rt])
    allowed_suffix=set(suffix)
    save=dict(held_route=held,train_source=tr,test_source=te,train_start_rows=rs,train_target_rows=re,
              train_route=rt,prefix_names=np.array(levels),prefix_means=source_mu,
              readout_mean=mu,mean_basis=M,mean_singular_values=sv,mean_fit_groups=np.array(levels+list(train)),
              mean_fit_vectors=library_means,panel_index=ranking,panel_A=genes[ranking[:16:2]],
              panel_B=genes[ranking[1:16:2]],targets=genes[ranking[16:]],donor_index=donor,
              measured_A=A[te],measured_B=B[te],test_clone=clones[te],test_first=lib[te])
    raw_axes=wm.axes(G,resid[:,16:],tr,w,limited,save)
    centered_A,centered_B=resid[:,:16:2],resid[:,1:16:2]
    bfit=wm.fit(centered_A[tr],centered_B[tr],w,save,"B_given_A",False)
    innovation=centered_B-bfit(centered_A)
    state_models={}
    for tag,P in raw_axes.items():
        residual_axes=P-M@(M.T@P)
        U,S,_=np.linalg.svd(residual_axes,full_matrices=False)
        if min(S)<1e-8:
            raise ValueError("A residual direction is collinear with the three mean directions")
        # Diagonal dynamics have a specified coordinate orientation in this subspace.
        _,rot=np.linalg.eigh(U.T@save["within_prefix_covariance"]@U)
        D=np.column_stack((M,U@rot[:,::-1]))
        np.testing.assert_allclose(D.T@D,np.eye(7),atol=1e-10)
        save[tag+"_decoder"]=D
        z=(G-mu)@D
        prior=(srcmu[te,16:]-mu)@D
        dz=resid[tr,16:]@D
        a_gain=wm.fit(centered_A[tr],dz,w,save,tag+"_A",False)
        b_gain=wm.fit(innovation[tr],dz-a_gain(centered_A[tr]),w,save,tag+"_B",False)
        da=a_gain(centered_A[te]);db=b_gain(innovation[te])
        sa,sb=np.full_like(prior,np.nan),np.full_like(prior,np.nan)
        ok=donor>=0
        sa[ok]=prior[ok]+da[donor[ok]]
        sb[ok]=prior[ok]+da[ok]+db[donor[ok]]
        states={"0":prior,"A":prior+da,"AB":prior+da+db,"swap_A":sa,"swap_B":sb}
        for name,state in states.items():
            save[tag+"_"+name+"_cut"]=state
        transition={}
        for suf in sorted(allowed_suffix):
            take=suffix==suf
            q=balanced_route(rt[take])
            x,y=z[rs[take]],z[re[take]]
            xmu,ymu=q@x,q@y
            cov=q@((x-xmu)*(y-ymu));var=q@(x-xmu)**2
            lam=max(.1*var.mean(),1e-7)
            rho=np.clip((cov+lam*np.exp(-1))/(var+lam),np.exp(-4),1.)
            bias=ymu-rho*xmu
            transition[suf]=rho,bias
            save[tag+"_"+suf+"_rho"]=rho;save[tag+"_"+suf+"_shift"]=bias
        state_models[tag]=(D,states,transition)
    q=balanced_route(rt)
    direct={}
    response=np.column_stack((G[re],G[re]-G[rs]))
    marker={"0":None,"A":A,"AB":vals[:,:16]}
    for label,m in marker.items():
        direct[label]=fit_direct(design(lib[rs],suffix,None if m is None else m[rs],levels,False),
                        response,q,save,"direct_"+label,.1)
    additive=fit_direct(design(lib[rs],suffix,None,levels,True),response,q,save,"additive",1e-6)
    def add(metric,route,method,ids,pred,truth):
        keep=np.isfinite(pred).all(1)
        for c,err in zip(ids[keep],((pred[keep]-truth[keep])**2).mean(1)):
            losses.append((held,k,metric,route,method,c,float(err)))
    route_predictions={}
    for route,e in edges.items():
        suf=route.split("to")[1]
        if suf not in allowed_suffix:
            continue
        test=e[np.isin(e[:,0],te)]
        src,end=test.T
        pos=np.array([ix[r] for r in src],int)
        sufcol=np.full(len(src),suf)
        save[route+"_test"]=test
        pred={}
        # No observed terminal RNA enters any deployable prediction.
        for tag,(D,states,transition) in state_models.items():
            rho,bias=transition[suf]
            for info,s0 in states.items():
                s=s0[pos]
                half=wm.advance(s,rho,bias,14)
                final=wm.advance(half,rho,bias,14)
                np.testing.assert_allclose(final,s*rho+bias,equal_nan=True,atol=1e-9)
                y=mu+final@D.T
                name=tag+"_"+info
                pred[name]=y,(final-s)@D.T
                save[route+"_"+name+"_day14"]=half
                save[route+"_"+name+"_endstate"]=final
        for info,m in marker.items():
            blocks=design(lib[src],sufcol,None if m is None else m[src],levels,False)
            pred["direct_"+info]=np.hsplit(direct[info](blocks),2)
        pred["additive"]=np.hsplit(additive(design(lib[src],sufcol,None,levels,True)),2)
        truth=counts[end][:,ranking[16:]].toarray()
        change=truth-counts[src][:,ranking[16:]].toarray()
        save[route+"_truth"],save[route+"_actual_change"]=truth,change
        for tag,(D,_,_) in state_models.items():
            pred[tag+"_oracle_projection"]=mu+((truth-mu)@D)@D.T,(change@D)@D.T
            for info in ("0","A","AB"):
                y,diff=pred[tag+"_"+info]
                floor,floor_change=pred[tag+"_oracle_projection"]
                np.testing.assert_allclose(((truth-y)**2).mean(1),
                          ((truth-floor)**2).mean(1)+((floor-y)**2).mean(1),atol=1e-9)
                np.testing.assert_allclose(((change-diff)**2).mean(1),
                          ((change-floor_change)**2).mean(1)+((floor_change-diff)**2).mean(1),atol=1e-9)
        pred["zero_change"]=np.full_like(truth,np.nan),np.zeros_like(change)
        for name,(y,dy) in pred.items():
            save[route+"_"+name+"_endpoint"]=y
            save[route+"_"+name+"_change"]=dy
            if held=="seen" or held==route:
                add("endpoint",route,name,clones[src],y,truth)
                add("change",route,name,clones[src],dy,change)
        route_predictions[route]=(dict(zip(src,range(len(src)))),pred)
    for pair,trip in triplets.items():
        a,b=pair.split("__")
        if ((held!="seen" and held not in (a,b))
                or a not in route_predictions or b not in route_predictions):
            continue
        test=trip[np.isin(trip[:,0],te)]
        src,i,j=test.T
        if not len(src):
            continue
        truth=counts[i][:,ranking[16:]].toarray()-counts[j][:,ranking[16:]].toarray()
        save[pair+"_test"]=test;save[pair+"_truth"]=truth
        ia,pa=route_predictions[a];ib,pb=route_predictions[b]
        left=[ia[r] for r in src];right=[ib[r] for r in src]
        contrasts={name:y[left]-pb[name][0][right] for name,(y,_) in pa.items() if name!="zero_change"}
        contrasts["zero_contrast"]=np.zeros_like(truth)
        for name,v in contrasts.items():
            save[pair+"_"+name+"_contrast"]=v
            add("branch",pair,name,clones[src],v,truth)
            for l,r in combinations(range(len(src)),2):
                err=(v[l]-v[r])-(truth[l]-truth[r])
                if np.isfinite(err).all():
                    for c in clones[src[[l,r]]]:
                        losses.append((held,k,"clone_by_branch",pair,name,c,float(np.mean(err**2))))
    save["measured_cut"]=counts[te][:,ranking[16:]].toarray()
    np.savez_compressed(path/f"fold_{k}.npz",**save)


def metrics(frame):
    scores={}
    for (metric,method),g in frame.groupby(["metric","method"]):
        # Each held-side scenario first gets one vote for a given clone / path pair.
        cell=g.groupby(["held","route","clone"]).mse.mean().groupby(["route","clone"]).mean()
        byroute=cell.groupby("route").mean()
        scores.setdefault(metric,{})[method]=dict(
            equal_clone_rmse=float(np.sqrt(cell.groupby("clone").mean().mean())),
            equal_route_rmse=float(np.sqrt(byroute.mean())),clone_routes=len(cell),clones=len(set(cell.index.get_level_values("clone"))),
            by_route_rmse={str(r):float(np.sqrt(v)) for r,v in byroute.items()})
    return scores


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ("groups","counts","genes","routes","run","out"):
        ap.add_argument("--"+k,type=Path,required=True)
    a=ap.parse_args()
    original=json.loads((a.run/"summary.json").read_text())
    hashes={k:wm.fingerprint(getattr(a,k)) for k in ("groups","counts","genes","routes")}
    assert original["sha256"]==hashes and a.out.resolve()!=a.run.resolve()
    data=raw_tables(a)
    a.out.mkdir(parents=True,exist_ok=True)
    records=[]
    for held in ["seen",*data[5]]:
        p=a.out/held;p.mkdir(exist_ok=True)
        for k in range(5):
            model(k,held,data,p,records)
    df=pd.DataFrame(records,columns=["held","fold","metric","route","method","clone","mse"])
    df.to_csv(a.out/"unit_losses.csv",index=False)
    out={"script_sha256":wm.fingerprint(Path(__file__)),"raw_sha256":hashes,
         "input_units_sha256":wm.fingerprint(a.run/"units.npz"),"source_implementation_sha256":wm.fingerprint(Path(wm.__file__)),
         "clock_days":28,"rank":7,"physical_unit":"Retrospectively selected WM989 clone descendants, one library per path.",
         "restricted_holdout":"Every training endpoint and constraint mentioning the forbidden route is removed. Structural entry of clones in the original archive was conditioned on detection in at least one historical triplet.",
         "decoder":"One global training RNA mean plus one linear seven-dimensional decoder, independent of route and action. Three library-mean PCs + four within-prefix dimensions.",
         "seen":metrics(df[df.held=="seen"]),"globally_held_route":metrics(df[df.held!="seen"]),
         "each_held_route":{r:metrics(g) for r,g in df[df.held!="seen"].groupby("held")}}
    (a.out/"summary.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
