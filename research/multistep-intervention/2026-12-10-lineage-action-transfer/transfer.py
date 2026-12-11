"""Predict a lineage's next CHLA-9 population RNA and its split-sample functional screen."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd


STAGES = [name+str(k) for k in range(1,6) for name in ("vdc","ec")]
TABULA = "3eb4008e2ff2f897d67a4a51d506bcc4fd1208d7cc1c714d04f961537465db0e"
CATALOG = "93ca014b5d7ebf40824979735530aabbda70a8d8008252f53c6189a27fd960c6"
PENALTIES = (.01,.1,1.)


def sha(path):
    digest=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""):
            digest.update(block)
    return digest.hexdigest()


def prepare(args):
    import pyreadr
    counts=args.raw/"all_raw_counts.rds"
    raw=pyreadr.read_r(str(counts))[None]
    raw=raw.dropna(subset=["gene_symbol"])
    matrix=raw.groupby(["sample_id","gene_symbol"],observed=True).raw_count_avg.sum().unstack(fill_value=0)
    matrix.index=matrix.index.astype(str)
    values=matrix.to_numpy(dtype=float)
    if not np.isfinite(values).all() or values.min()<0 or np.min(values.sum(1))<=0:
        raise ValueError("Bad count library")
    features=pd.read_csv(args.catalog,sep="\t",dtype=str)
    if sha(args.catalog)!=CATALOG or len(features)!=2048:
        raise ValueError("Fixed pretraining vocabulary required")
    ix=matrix.columns.get_indexer(features.gene_symbol)
    mask=ix>=0
    norm=np.zeros((len(matrix),2048),dtype=np.float32)
    norm[:,mask]=np.log1p(values[:,ix[mask]]*10000/values.sum(1,keepdims=True))
    samples=matrix.index.to_numpy(dtype=str); sample_index={v:k for k,v in enumerate(samples)}
    files={counts.name:sha(counts)}
    frames={}; menus={}; available={}
    for stage in STAGES:
        path=args.raw/(stage+"_cs_processed.rds")
        files[path.name]=sha(path)
        screen=pyreadr.read_r(str(path))[None]
        screen=screen.loc[~screen.drug.isin(["DMSO","STS"])].copy()
        for key in ("drug","tech_rep","ev_rep"):
            screen[key]=screen[key].astype(str)
        screen["dose"]=pd.to_numeric(screen.dose_conc.astype(str),errors="raise")
        if not np.isfinite(screen.dose).all():
            raise ValueError(stage+" invalid numerical concentrations")
        treated=screen[screen.ev_rep.isin([str(i) for i in range(1,8)])]
        frames[stage]=treated.groupby(["ev_rep","drug","dose","tech_rep"],observed=True).value_norm.mean()
        menus[stage]=set(zip(treated.drug,treated.dose))
        available[stage]={"screen_lineages":sorted(screen.ev_rep.unique().tolist()),
                          "rna_lineages":[g for g in range(1,11) if f"{stage}.{g}" in sample_index]}
    actions=sorted(set.intersection(*menus.values()))
    # Pick the smallest identical numeric concentration available for that drug in
    # every scheduled stage. This rule uses the protocol and never a response.
    actions=[next(a for a in actions if a[0]==key) for key in sorted({a[0] for a in actions})]
    if len(actions)<2:
        raise ValueError("Fewer than two drug/dose identities recur across all ten scheduled stages")
    records=[]; reps=[]; missing=[]
    for k,stage in enumerate(STAGES):
        for lineage in range(1,8):
            cur=f"{stage}.{lineage}"; prev=f"{STAGES[k-1]}.{lineage}" if k else "wt.0"
            if cur not in sample_index or prev not in sample_index:
                missing.append([cur,prev,"current or immediately preceding RNA unavailable"]);continue
            keys=[(str(lineage),drug,dose,str(r)) for drug,dose in actions for r in (1,2,3)]
            val=frames[stage].reindex(pd.MultiIndex.from_tuples(keys,names=frames[stage].index.names)).to_numpy(float)
            if not np.isfinite(val).all():
                missing.append([cur,prev,"incomplete exact-dose triplicate screen"]);continue
            records.append((lineage,k,sample_index[prev],sample_index[cur]))
            reps.append(val.reshape(len(actions),3))
    if not records:
        raise ValueError("No fully matched lineage transitions")
    lin,phase,start,mid=np.array(records).T
    data=dict(lineage=lin,phase=phase,start=start,mid=mid,samples=samples,genes=features.gene_id.to_numpy(str),
              symbols=features.gene_symbol.to_numpy(str),observed=mask,rna=norm,replicates=np.array(reps),
              action_id=np.array([x for x,_ in actions]),action_concentration=np.array([v for _,v in actions]))
    audit=dict(source_files=files,stages=STAGES,by_stage=available,exact_common_doses=len(actions),
               matched_records=len(records),eligible_lineages=sorted(set(map(int,lin))),omissions=missing,
               stage_records={stage:int((phase==k).sum()) for k,stage in enumerate(STAGES)},
               measured_native_genes=int(mask.sum()),catalog_hash=CATALOG,
               timeline="Alternate VDC/EC for five cycles. Exposure followed by washout and recovery to confluence; elapsed recovery intervals are not observed.",
               sampling="Same recovered lineage and cycle split for sequencing and screen; no per-well calendar timestamps supplied here.",
               repeated="R1–R7 treated lineages descended from one parent. Three within-menu readings are technical replicates. First edge shares WT RNA.",
               history="Drug exposures and relative phase are known. Future RNA is available only as a training label, scored outcome or measured-restart diagnostic.")
    return data,audit


def static_states(d,args):
    import torch
    from src.world.training import read,load_world
    if sha(args.parent)!=TABULA:
        raise ValueError("Frozen Tabula pilot parent required")
    info=read(str(args.parent),"cpu")
    np.testing.assert_array_equal(info["schema"]["feature_names"],d["genes"])
    model=load_world(info,args.device).eval().requires_grad_(False)
    with np.load(args.static_bank,allow_pickle=False) as b:
        tr=b["split"]=="train"; donor=b["donor"][tr]; src=b["source_id"][tr]
        if tr.sum()!=2080 or len(set(donor))!=19 or len(set(src))!=2080 or not all(str(q).startswith("53d208b0-2cfd-4366-9866-c3c6114081bc/") for q in src):
            raise ValueError("Expected 2,080 training bags from the independently pre-trained Tabula pilot")
        x=b["z"][tr].astype(float)
        q=np.array([1/(len(np.unique(donor))*np.count_nonzero(donor==s)) for s in donor])
        mu=q@x;sd=np.sqrt(q@(x-mu)**2);sd[sd<1e-8]=1.
        a=(x-mu)/sd
        ev,V=np.linalg.eigh(a.T@(q[:,None]*a))
        basis=V[:,-8:][:,::-1].copy();scale=np.sqrt(ev[-8:][::-1])
    mean=torch.tensor(info["stats"]["mean"],dtype=torch.float32,device=args.device)
    std=torch.tensor(info["stats"]["std"],dtype=torch.float32,device=args.device)
    vals=torch.as_tensor(d["rna"],device=args.device)[:,None,:]
    mask=torch.as_tensor(d["observed"],device=args.device)[None,None,:].expand_as(vals)
    with torch.inference_mode():
        encoded,_=model.encoder(torch.where(mask,(vals-mean)/std,0.),mask)
        z=((encoded-model.latent_mean)/model.latent_std)[:,0].cpu().numpy().astype(float)
    return (z-mu)/sd@basis/scale,dict(static_mean=mu,static_scale=sd,static_projection=basis,static_pc_sd=scale)


def unit_weights(lineage):
    labs,idx,count=np.unique(lineage,return_inverse=True,return_counts=True)
    return 1/(len(labs)*count[idx])


def fit(x,y,w,penalty):
    q=w/w.sum(); xm=q@x;ym=q@y
    scale=np.sqrt(q@(x-xm)**2);scale[scale<1e-7]=1.
    scale*=np.sqrt(x.shape[1])
    a=(x-xm)/scale
    if a.shape[1]>len(a):
        b=np.sqrt(q)[:,None]*a
        coef=b.T@np.linalg.solve(b@b.T+penalty*np.eye(len(b)),np.sqrt(q)[:,None]*(y-ym))
    else:
        coef=np.linalg.solve(a.T@(q[:,None]*a)+penalty*np.eye(a.shape[1]),a.T@(q[:,None]*(y-ym)))
    return {"mean":xm,"scale":scale,"bias":ym,"coef":coef}


def apply(m,x):
    return (x-m["mean"])/m["scale"]@m["coef"]+m["bias"]


def context(phase):
    # The clock here is the ordered treatment/recovery episode, not days.
    return np.column_stack((phase%2,phase/10.))


def conditioned(z,phase):
    c=context(phase)
    return np.column_stack((z,c,z*c[:,:1]))


def train_field(z0,z1,phase,line,idx):
    start=z0[idx];delta=z1[idx]-start
    nodes,q=np.polynomial.legendre.leggauss(3)
    x=np.vstack([conditioned(start+(r+1)*delta/2,phase[idx]) for r in nodes])
    w=unit_weights(line[idx])
    return fit(x,np.tile(delta,(3,1)),np.concatenate([v*w/2 for v in q]),.1)


def propagate(z,phase,model):
    for _ in range(4):
        slope=apply(model,conditioned(z,phase))
        z=z+.25*apply(model,conditioned(z+.125*slope,phase))
    return z


def direct_inputs(z0,rna,phase,label):
    # Divide blocks by their own RMS width after training standardization
    # so thousands of RNA measurements cannot suppress the known protocol.
    z=z0 if label=="latent" else rna
    return [z,context(phase),z*(phase%2)[:,None]]


def direct_fit(blocks,y,line,idx,penalty):
    q=unit_weights(line[idx]);sw=np.sqrt(q)[:,None]
    gram=np.zeros((len(idx),len(idx)))
    out={"rows":idx,"bias":q@y[idx],"penalty":np.array(penalty)}
    for k,b in enumerate(blocks):
        x=b[idx];mu=q@x;sd=np.sqrt(q@(x-mu)**2);sd[sd<1e-7]=1.
        sd*=np.sqrt(b.shape[1]*len(blocks))
        xw=(x-mu)/sd*sw
        out[f"m{k}"]=mu;out[f"s{k}"]=sd
        gram+=xw@xw.T
    dual=np.linalg.solve(gram+penalty*np.eye(len(idx)),sw*(y[idx]-out["bias"]))
    out["dual"]=sw*dual
    return out


def direct_predict(m,blocks,rows):
    train=m["rows"]; K=np.zeros((len(rows),len(train)))
    for k,x in enumerate(blocks):
        mu,sd=m[f"m{k}"],m[f"s{k}"]
        K+=((x[rows]-mu)/sd)@((x[train]-mu)/sd).T
    return m["bias"]+K@m["dual"]


def branch_mse(err):
    # Mean squared error over all unordered second-action contrasts.
    n=err.shape[-1]
    return (2*n/(n-1))*np.var(err.astype(float),axis=-1)


def direct(z0,rna,phase,line,y,tr,te):
    configs=[];candidates={}
    for kind in ("latent","rna"):
        blocks=direct_inputs(z0,rna,phase,kind)
        for alpha in PENALTIES:
            losses=[]
            for group in np.unique(line[tr]):
                learn=tr[line[tr]!=group];val=tr[line[tr]==group]
                m=direct_fit(blocks,y,line,learn,alpha)
                losses.append(branch_mse(direct_predict(m,blocks,val)-y[val]).mean())
            configs.append((float(np.mean(losses)),kind,alpha))
        best=min((c for c in configs if c[1]==kind),key=lambda c:c[0])
        m=direct_fit(blocks,y,line,tr,best[2])
        candidates[kind]=(direct_predict(m,blocks,te),m)
    _,winner,alpha=min(configs,key=lambda c:c[0])
    return candidates,winner,alpha,configs


def folds(d,forward):
    line,phase=d["lineage"],d["phase"]
    cycle=phase//2
    origin_cycle=np.where(phase==0,-1,(phase-1)//2)
    for a,b in itertools.combinations(sorted(set(line)),2):
        held=np.isin(line,[a,b])
        for k in sorted(set(cycle)):
            candidates=held&(cycle==k)
            # Use only same-stage pairs of genuinely different held cultures.
            matched=[v for v in np.unique(phase[candidates]) if (candidates&(phase==v)).sum()==2]
            te=np.flatnonzero(candidates&np.isin(phase,matched))
            if not len(te):
                continue
            safe=(cycle<k) if forward else ((cycle!=k)&(origin_cycle!=k))
            tr=np.flatnonzero(~held&safe)
            if len(np.unique(line[tr]))<3 or len(tr)<4 or set(phase[te]%2)-set(phase[tr]%2):
                continue
            assert not set(line[tr])&set(line[te]) and not set(cycle[tr])&set(cycle[te])
            assert not set(origin_cycle[tr])&set(cycle[te])
            if forward:
                assert np.max(phase[tr])<np.min(phase[te])
            yield tr,te


def run_fold(d,z,tr,te):
    line,phase=d["lineage"],d["phase"]
    s,m=d["start"],d["mid"];z0,z1=z[s],z[m]
    raw=d["rna"][:,d["observed"]].astype(float); y=d["replicates"].mean(2)
    wt=unit_weights(line[tr])
    field=train_field(z0,z1,phase,line,tr)
    mid=propagate(z0[te],phase[te],field)
    # The suffix is defined by the actual drug at the recorded concentration;
    # each output column is its functional response. There is no post-drug RNA.
    decoder=fit(conditioned(z1[tr],phase[tr]),y[tr],wt,.1)
    def read(zv):
        return apply(decoder,conditioned(zv,phase[te]))
    donor=np.array([te[(phase[te]==phase[r])&(line[te]!=line[r])].item() for r in te])
    pos={v:k for k,v in enumerate(te)}
    borrowed=np.array([pos[r] for r in donor])
    swap=z0[te]+mid[borrowed]-z0[donor]
    predictions={"open":read(mid),"skip":read(z0[te]),"restart":read(z1[te]),"swap":read(swap),
                 "swap_whole":read(mid[borrowed])}
    midreader=fit(np.vstack((z0[tr],z1[tr])),np.vstack((raw[s[tr]],raw[m[tr]])),np.tile(wt/2,2),.1)
    common=[]
    for ph in phase[te]:
        idx=tr[(phase[tr]%2)==(ph%2)]
        common.append(unit_weights(line[idx])@y[idx])
    predictions["prefix_mean"]=np.vstack(common)
    matched,choice,alpha,grid=direct(z0,raw[s],phase,line,y,tr,te)
    for kind,(yp,_) in matched.items():
        predictions["direct_"+kind]=yp
    predictions["direct_selected"]=matched[choice][0]
    detail={"train":tr,"test":te,"donor":donor,"source_sample":s[te],"mid_sample":m[te],
            "origin_z":z0[te],"mid_pred_z":mid,"mid_real_z":z1[te],"mid_swap_z":swap,
            "mid_pred_rna":apply(midreader,mid),"mid_start_rna":raw[s[te]],"mid_real_rna":raw[m[te]],
            "truth":y[te],"direct_choice":np.array(choice),"direct_penalty":np.array(alpha),
            "direct_validation":np.array([[0 if k=="latent" else 1,a,v] for v,k,a in grid])}
    detail.update(predictions)
    for name,model in (("field",field),("decoder",decoder),("midreader",midreader),
                       ("direct_latent",matched["latent"][1]),("direct_rna",matched["rna"][1])):
        for key,value in model.items():
            detail["w_"+name+"_"+key]=value
    return detail,predictions


def summarized(rows,pairs,d):
    # A lineage-stage can appear in several held-pair fits. Average its losses
    # first. Drug pairs, overlapping folds and technical wells are not replicates.
    data=pd.DataFrame(rows,columns=["method","lineage","phase","menu_mse","branch_mse","rna_mid_mse"])
    pair=pd.DataFrame(pairs,columns=["method","left","right","phase","interaction_mse"])
    methods={}
    for method,frame in data.groupby("method",sort=True):
        df=frame.groupby(["lineage","phase"],as_index=False).mean(numeric_only=True)
        per_line=df.groupby("lineage").mean(numeric_only=True)
        by_phase=df.groupby("phase").mean(numeric_only=True)
        pp=pair[pair.method==method].copy()
        per_pair=pp.groupby(["left","right"],as_index=False).interaction_mse.mean()
        per_stage=pp.groupby("phase").interaction_mse.mean()
        # Give each physical lineage equal influence even when some pairs have
        # fewer eligible stages. Provide pair- and stage-equal variants separately.
        side=pd.concat([pp.rename(columns={"left":"lineage"}),pp.rename(columns={"right":"lineage"})],
                       ignore_index=True)
        side=side.groupby(["lineage","phase"],as_index=False).interaction_mse.mean()
        by_line=side.groupby("lineage").interaction_mse.mean()
        methods[method]={"menu_rmse":float(np.sqrt(per_line.menu_mse.mean())),
                         "branch_contrast_rmse":float(np.sqrt(per_line.branch_mse.mean())),
                         "lineage_by_action_rmse":float(np.sqrt(by_line.mean())),
                         "lineage_by_action_pair_equal_rmse":float(np.sqrt(per_pair.interaction_mse.mean())),
                         "lineage_by_action_stage_equal_rmse":float(np.sqrt(per_stage.mean())),
                         "lineages":{str(int(k)):{"branch_rmse":float(np.sqrt(r.branch_mse)),
                                                  "interaction_rmse":float(np.sqrt(by_line.loc[k]))}
                                     for k,r in per_line.iterrows()},
                         "stages":{STAGES[int(k)]:{"branch_rmse":float(np.sqrt(r.branch_mse)),
                                                  "interaction_rmse":float(np.sqrt(per_stage.loc[k]))}
                                   for k,r in by_phase.iterrows()}}
        if method in ("open","skip"):
            methods[method]["mid_rna_rmse"]=float(np.sqrt(per_line.rna_mid_mse.mean()))
    return {"unique_lineages":int(data.lineage.nunique()),"unique_stages":int(data.phase.nunique()),
            "unique_lineage_stage_menus":int(len(data[["lineage","phase"]].drop_duplicates())),
            "unique_lineage_pair_stages":int(len(pair[["left","right","phase"]].drop_duplicates())),
            "scores":methods}


def experiment(d,z,args,forward):
    name="past_only" if forward else "leave_lineages_and_cycle"
    path=args.out/name;path.mkdir(exist_ok=True)
    rows=[];pairs=[];fold_count=0
    for f,(tr,te) in enumerate(folds(d,forward)):
        det,preds=run_fold(d,z,tr,te)
        np.savez_compressed(path/f"fold_{f:03d}.npz",**det)
        y=det["truth"]; lin=d["lineage"][te];ph=d["phase"][te]
        for key,pred in preds.items():
            err=pred-y
            mid_err={"open":det["mid_pred_rna"],"skip":det["mid_start_rna"]}.get(key)
            midpoint=np.mean((mid_err-det["mid_real_rna"])**2,axis=1) if mid_err is not None else np.full(len(y),np.nan)
            for l,stage,me,be,mm in zip(lin,ph,np.mean(err**2,axis=1),branch_mse(err),midpoint):
                rows.append((key,int(l),int(stage),float(me),float(be),float(mm)))
            for stage in np.unique(ph):
                inds=np.flatnonzero(ph==stage);assert len(inds)==2
                a,b=sorted(inds,key=lambda idx:lin[idx])
                pairs.append((key,int(lin[a]),int(lin[b]),int(stage),float(branch_mse(err[a]-err[b]))))
        fold_count+=1
    if not fold_count:
        return {"folds":0,"reason":"No same-stage held-lineage pairs with three eligible training lineages and a matching historical prefix type."}
    result=summarized(rows,pairs,d)
    pd.DataFrame(rows,columns=["method","lineage","phase","menu_mse","branch_mse","rna_mid_mse"]).to_csv(path/"window_losses.csv",index=False)
    pd.DataFrame(pairs,columns=["method","left","right","phase","interaction_mse"]).to_csv(path/"paired_losses.csv",index=False)
    return {"folds":fold_count,**result}


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ("raw","catalog","parent","static-bank","out"):
        cli.add_argument("--"+k,type=Path,required=True)
    cli.add_argument("--device",default="cuda")
    cli.add_argument("--audit-only",action="store_true")
    args=cli.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    d,audit=prepare(args)
    audit["planned_folds"]={k:sum(1 for _ in folds(d,f)) for k,f in (("double",False),("past_only",True))}
    if not audit["planned_folds"]["double"]:
        raise ValueError("No eligible double-held test folds")
    (args.out/"source_audit.json").write_text(json.dumps(audit,indent=2)+"\n",encoding="utf8")
    printed={k:audit[k] for k in ("matched_records","measured_native_genes","stage_records","exact_common_doses","planned_folds")}
    print(json.dumps(printed),flush=True)
    if args.audit_only:
        return
    z,w=static_states(d,args)
    np.savez_compressed(args.out/"populations.npz",**d,static_z=z,**w)
    result={"parent_sha256":TABULA,"static_bank_sha256":sha(args.static_bank),"genes_sha256":CATALOG,
            "rank":8,"unit":"recovered lineage population","observed_suffix":"drug screen response, no post-suffix RNA",
            "raw_expression":"log1p CP10k bulk; denominator sums all annotated author symbols",
            "common_numeric_concentrations":len(d["action_id"]),"matched_records":len(d["lineage"])}
    for approach,fw in (("leave_lineages_and_cycle",False),("past_only",True)):
        result[approach]=experiment(d,z,args,fw)
        print(approach,result[approach]["folds"],flush=True)
    (args.out/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
