"""Independently audit joint-state trajectories, training sources and gradient routing."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from verify import TABULA_SHA, VOCAB_SHA, require, balance


TABULA_ID = "53d208b0-2cfd-4366-9866-c3c6114081bc"


def static_source(folder, ids, gene_names):
    def column(name):
        return np.load(folder/(name+".npy"),allow_pickle=False,mmap_mode="r")
    same = np.testing.assert_array_equal
    genes = column("feature_names")
    same(genes,gene_names)
    require(hashlib.sha256("\n".join(genes).encode()).hexdigest()==VOCAB_SHA,"Tabula RNA vocabulary")
    roles,studies,pops = (column(k) for k in ("split","source_dataset_id","source_id"))
    bags = np.asarray(ids,dtype=np.int64)
    require(len(bags)>0 and bags.min()>=0 and bags.max()<len(roles),"static bag index")
    require(set(studies)=={TABULA_ID} and set(roles[bags])=={"train"},"static study or split")
    require(len(set(pops))==len(roles),"static bag identity must be unique")
    donors=column("source_donor_id")
    require(not set(donors[bags]).intersection(donors[roles!="train"]),"overlapping static donors")
    ids=np.unique(bags)
    return {"dataset_id":TABULA_ID,"unique_training_bags":int(len(ids)),
            "source_donors":len(set(donors[ids])),"bag_population_ids_sha256":
            hashlib.sha256("\n".join(pops[ids]).encode()).hexdigest()}


def physical_windows(d):
    source={str(v):i for i,v in enumerate(d["source_id"])}
    require(len(source)==len(d["source_id"]),"ambiguous origin")
    pairs=set()
    for i,node in enumerate(d["target_id"]):
        j=source.get(str(node))
        if j is None:
            continue
        for k in ("trajectory_id","background_id","split","group_id","source_canonical_donor_id"):
            require(d[k][i]==d[k][j],"crossed physical source "+k)
        require(d["source_time_hours"][i]+d["elapsed_hours"][i]==d["source_time_hours"][j],"H2 times")
        pairs.add((i,j))
    for k in ("source_canonical_donor_id","group_id"):
        sets=[set(d[k][d["split"]==role]) for role in ("train","val","test")]
        require(all(not sets[i]&sets[j] for i in range(3) for j in range(i)),k+" overlaps roles")
    return pairs


def check_static_values(folder, parent, rawrows, saved, device):
    from src.world.training import load_world, read
    require(hashlib.sha256(parent.read_bytes()).hexdigest()==TABULA_SHA,"wrong static pretraining parent")
    model=read(parent,"cpu")
    world=load_world(model,device).eval()
    def column(name):
        return np.load(folder/(name+".npy"),mmap_mode="r",allow_pickle=False)
    split,donors=column("split")[rawrows],column("source_donor_id")[rawrows]
    cases=[]
    for donor in np.unique(donors[split=="train"]):
        rows=np.flatnonzero((donors==donor)&(split=="train"))
        cases.extend(rows[[0,-1]])
    cases=np.unique(cases)
    rna, valid, measured = (column(k) for k in ("source_x","source_valid","source_observed"))
    mean=torch.tensor(model["stats"]["mean"],dtype=torch.float32,device=device)
    sd=torch.tensor(model["stats"]["std"],dtype=torch.float32,device=device)
    worst=0.
    with torch.no_grad():
        for ids in np.array_split(cases,max(1,(len(cases)+7)//8)):
            source=rawrows[ids]
            xx=torch.tensor(rna[source],device=device)
            ok=torch.tensor(valid[source],device=device)
            mask=ok[:,:,None] & torch.tensor(measured[source],device=device)[:,None]
            enc,_=world.encoder(torch.where(mask,(xx-mean)/sd,0),mask)
            norm=(enc-world.latent_mean)/world.latent_std
            z=(norm*ok[:,:,None]).sum(1)/ok.sum(1,keepdim=True)
            actual=z.cpu().numpy()
            np.testing.assert_allclose(actual,saved[ids],atol=3e-5,rtol=2e-5)
            worst=max(worst,float(np.abs(actual-saved[ids]).max()))
    return {"verified_static_bags":int(len(cases)),"max_abs_error":worst}


def compare(actual,expected,name,tol=2e-5):
    np.testing.assert_allclose(actual,expected,rtol=tol,atol=tol,err_msg=name)


def pool_rmse(pred,truth,pool):
    good=np.isfinite(pred).all(1)
    if not good.any():
        return {},None
    errors=np.sqrt(np.mean((pred[good].astype(float)-truth[good].astype(float))**2,axis=1))
    by={str(k):float(errors[pool[good]==k].mean()) for k in np.unique(pool[good])}
    return by,float(np.mean(list(by.values())))


def archive(path):
    with np.load(path,allow_pickle=False) as items:
        return {k:items[k] for k in items.files}


ARMS=("frozen","detach","joint")
PARAM=("projection","A","offset","clock","reader","intercept")
STATE=PARAM+("cov","eigscale")


def digest(items):
    h=hashlib.sha256()
    for key in sorted(items):
        h.update(key.encode())
        h.update(np.ascontiguousarray(items[key]).tobytes())
    return h.hexdigest()


def advance(z,t,h,s,params):
    def field(state,time):
        c=np.log1p(time)
        return state @ params["A"]+params["offset"][s]+np.column_stack((c,c*c))@params["clock"]
    width=h[:,None]/4
    for k in range(4):
        now=t+h*k/4
        z=z+width*field(z+(width/2)*field(z,now),now+h/8)
    return z


def geometry(bags,w,folder,features):
    ids=bags["row"]
    require(np.array_equal(ids,np.arange(len(ids))),"static bank row order")
    for k,raw in (("donor","source_donor_id"),("source_id","source_id"),("group","group_id"),("split","split")):
        np.testing.assert_array_equal(bags[k],np.load(folder/(raw+".npy"),mmap_mode="r")[ids])
    use=np.flatnonzero(bags["split"]=="train")
    np.testing.assert_array_equal(use,w["static_train_rows"])
    result=static_source(folder,use,features)
    q=balance(bags["donor"][use],bags["source_id"][use])
    x=bags["z"][use].astype(float)
    mu=np.average(x,axis=0,weights=q)
    sd=np.sqrt(np.average((x-mu)**2,axis=0,weights=q))
    sd[sd<1e-8]=1
    x=(x-mu)/sd
    cov=(x*q[:,None]).T@x
    v,p=np.linalg.eigh(cov)
    p=p[:,::-1][:,:8]
    for k,arr in (("static_mean",mu),("static_scale",sd),("static_cov",cov),("pc_sd",np.sqrt(v[-8:][::-1]))):
        compare(w[k],arr,k,2e-9)
    compare(w["static_pca"]@w["static_pca"].T,p@p.T,"static PCA subspace",2e-8)
    compare(w["initial_projection"],w["static_pca"],"static projection initialization")
    for arm in ("initial","fork",*ARMS):
        compare(w[arm+"_eigscale"],np.sqrt(v[-8:][::-1]),arm+" fixed PC scales")
        compare(w[arm+"_cov"],cov,arm+" static covariance")
    return result


def temporal(d,w,p,summary):
    same=np.testing.assert_array_equal
    pairs=physical_windows(d)
    i,j=p["first"],p["last"]
    require(len(i)==len(pairs) and set(zip(i,j))==pairs,"H2 coverage")
    for key,raw,rows in (("source_id","source_id",i),("mid_id","source_id",j),("end_id","target_id",j),
                         ("group_id","group_id",i),("trajectory_id","trajectory_id",i),("split","split",i),
                         ("background_id","background_id",i),("source_canonical_donor_id","source_canonical_donor_id",i)):
        same(p[key],d[raw][rows])
    tr=d["split"]=="train"
    g,trajectory=d["group_id"],d["trajectory_id"]
    names,s=np.unique(d["background_id"],return_inverse=True)
    same(w["et"],np.flatnonzero(tr)); same(w["it"],i[tr[i]]); same(w["jt"],j[tr[i]])
    for key,rows in (("we",np.flatnonzero(tr)),("wh",i[tr[i]])):
        compare(w[key],balance(s[rows],g[rows],trajectory[rows]),key,2e-8)
    require(digest({key:w[key] for key in ("et","it","jt","we","wh")})==summary["shared_training_indices_hash"],
            "common full-batch schedule fingerprint")
    unit=np.array([np.median(d["elapsed_hours"][tr&(s==n)]) for n in range(len(names))])
    support=np.stack([(d["source_mask"][tr&(s==n)]&d["target_mask"][tr&(s==n)]).all(0) for n in range(len(names))])
    same(w["studies"],names); same(w["support"],support); same(w["time_unit"],unit)
    mu,sd=w["static_mean"],w["static_scale"]
    x0,x1=(d["source_z"]-mu)/sd,(d["target_z"]-mu)/sd
    t,h=d["source_time_hours"]/unit[s],d["elapsed_hours"]/unit[s]
    mask=support[s[i]]
    for k,y in (("source_rna",d["source_rna"][i]),("mid_rna",d["source_rna"][j]),("end_rna",d["target_rna"][j])):
        compare(p[k],np.where(mask,y,np.nan),k,1e-9)
    tags=np.column_stack((d["source_time_hours"][i],d["elapsed_hours"][i],d["elapsed_hours"][j]))
    donor=p["donor_window"]
    ok=donor>=0
    for row,k in enumerate(donor):
        eligible=(s[i]==s[i[row]])&(g[i]!=g[i[row]])&(d["split"][i]==d["split"][i[row]])&(tags==tags[row]).all(1)
        require((k>=0 and eligible[k]) if eligible.any() else k==-1, "swap eligibility")
    for arm in ARMS:
        par={k:w[arm+"_"+k].astype(float) for k in PARAM}
        q,r=np.linalg.qr(par["projection"])
        basis=q*np.where(np.diag(r)<0,-1.,1.)
        compare(basis,w[arm+"_effective_basis"],arm+" QR")
        z=x0@basis/w["pc_sd"]
        mid=advance(z[i],t[i],h[i],s[i],par)
        wrong=np.full_like(mid,np.nan)
        wrong[ok]=z[i[ok]]+mid[donor[ok]]-z[i[donor[ok]]]
        compare(p[arm+"_source_z"],z[i],arm+" source")
        compare(p[arm+"_true_mid_z"],z[j],arm+" observed midpoint")
        end={k:advance(start,t[j],h[j],s[j],par) for k,start in
             (("open",mid),("skip",z[i]),("restart",z[j]),("swap",wrong))}
        for name,zz in {"mid":mid,**end}.items():
            compare(p[arm+"_"+name+"_z"],zz,arm+" "+name)
            rna=zz@par["reader"]+par["intercept"][s[i]]
            compare(p[arm+"_"+name+"_rna"],np.where(mask,rna,np.nan),arm+" "+name+" log RNA")
    return x0,x1,t,h,s,support


def gradients(d,w,summary,arr,device):
    import joint_state as impl
    x0,x1,t,h,s,support=arr
    def cast(v):
        return torch.as_tensor(v,dtype=torch.float32,device=device)
    s=torch.as_tensor(s,device=device)
    mask=support[arr[4]]
    data={"x0":cast(x0),"x1":cast(x1),"t":cast(t),"h":cast(h),"s":s,"m":cast(mask),
          "y":cast(np.where(mask,d["target_rna"],0.))}
    index={k:torch.as_tensor(w[k],device=device) for k in ("et","it","jt","we","wh")}
    model=impl.World(w["static_pca"],w["pc_sd"],w["static_cov"],w["initial_reader"],w["initial_intercept"],device)
    for state,field in (("initial","initial_hash"),("fork","common_fork_hash")):
        vals={k:w[state+"_"+k] for k in STATE}
        require(digest(vals)==summary[field],"common initialization "+state)
    for k in ("projection","A","offset","clock","reader","intercept"):
        if k in ("A","offset","clock"):
            np.testing.assert_array_equal(w["initial_"+k],0.)
    for k in ("projection","eigscale","cov"):
        np.testing.assert_array_equal(w["initial_"+k],w["fork_"+k])
        np.testing.assert_array_equal(w["fork_"+k],w["frozen_"+k])
    initial=impl.objectives(model,data,index,"frozen",0.)[0].detach().cpu().numpy()
    compare(np.maximum(initial,1e-6),w["loss_scale"],"objective normalization")
    compare(w["warm_trace"][0,1:],initial,"warm start loss")
    require(w["warm_trace"].shape==(60,5) and np.all(w["warm_trace"][:,0]==0),"warm schedule")
    model.load_state_dict({k:cast(w["fork_"+k]) for k in STATE})
    param=tuple(getattr(model,k) for k in PARAM)
    def grad(outputs,inputs):
        vals=torch.autograd.grad(outputs,inputs,allow_unused=True,retain_graph=True)
        return [v if v is not None else torch.zeros_like(inp) for v,inp in zip(vals,inputs)]
    # Decompose the two-step gradient independently. For shared field parameters,
    # full traversal = gradient of the second call + gradient via the first state.
    q,r=torch.linalg.qr(model.projection)
    basis=q*torch.sign(torch.diag(r))
    it,jt=index["it"],index["jt"]
    def roll(z,rows):
        time,step,st=data["t"][rows],data["h"][rows],s[rows]
        def speed(xx,tt):
            c=tt.log1p()
            return xx @ model.A + model.offset[st]+c[:,None]*model.clock[0]+c.square()[:,None]*model.clock[1]
        for n in range(4):
            now=time+step*(n/4)
            v=speed(z,now)
            z=z+step[:,None]/4*speed(z+step[:,None]*v/8,now+step/8)
        return z
    def rna(zz,rows,weights):
        y=zz @ model.reader+model.intercept[s[rows]]
        err=(y-data["y"][rows]).square()
        return (weights*(err*data["m"][rows]).sum(1)/data["m"][rows].sum(1)).sum()
    mid=roll(data["x0"][it]@basis/model.eigscale,it)
    h2=rna(roll(mid,jt),jt,index["wh"])
    full=grad(h2,param)
    held=grad(rna(roll(mid.detach(),jt),jt,index["wh"]),param)
    gmid=grad(h2,(mid,))[0].detach()
    via=grad((mid*gmid).sum(),param)
    for f,c,v in zip(full,held,via):
        torch.testing.assert_close(f,c+v,rtol=5e-4,atol=2e-6)
    et=index["et"]
    h1=rna(roll(data["x0"][et]@basis/model.eigscale,et),et,index["we"])
    h1_grad=grad(h1,param)
    for arm in ARMS:
        losses,m=impl.objectives(model,data,index,arm,1.)
        got=grad(losses[3],param)
        for k,name in enumerate(PARAM):
            expect=held[k] if arm=="detach" else full[k]
            if arm=="frozen" and name=="projection":
                expect=torch.zeros_like(expect)
            torch.testing.assert_close(got[k],expect,rtol=6e-4,atol=2e-6)
        mg=grad(losses[3],(m,))[0]
        report=summary["shared_fork_gradient_probe"][arm]
        compare(report["d_h2_d_mid"],float(mg.norm()),arm+" midpoint gradient")
        compare(report["d_h2_d_projection"],float(got[0].norm()),arm+" representation gradient")
        compare(report["h2"],float(h2.detach()),arm+" H2 loss")
        g1=grad(losses[2],param)
        for k,name in enumerate(PARAM):
            expect=torch.zeros_like(g1[k]) if arm=="frozen" and name=="projection" else h1_grad[k]
            torch.testing.assert_close(g1[k],expect,rtol=6e-4,atol=2e-6)
        require(grad(losses[1],param)[0].abs().max().item()==0,"CFM target path entered the projection")
        trace=w[arm+"_trace"]
        require(trace.shape==(120,5),"arm step budget")
        compare(trace[:,0],np.zeros(120) if arm=="frozen" else np.minimum(1,np.arange(1,121)/30),arm+" ramp")
        compare(trace[0,1:],losses.detach().cpu().numpy(),arm+" common fork losses")
    require(full[0].norm().item()>0 and held[0].norm().item()==0 and gmid.norm().item()>0,"gradient signal")
    return {"joint_h2_projection_norm":float(full[0].norm()),"detached_h2_projection_norm":float(held[0].norm()),
            "joint_h2_midpoint_norm":float(gmid.norm()),"shared_field_first_leg_h2_gradient_norm":float(via[1].norm())}


def reader_initial(d,w,arr):
    x0,x1,_,_,s,support=arr
    tr=d["split"]=="train"
    st=np.tile(s[tr],2)
    z=(np.vstack((x0[tr],x1[tr]))@w["static_pca"])/w["pc_sd"]
    y=np.vstack((d["source_rna"][tr],d["target_rna"][tr]))
    q=balance(st,np.tile(d["group_id"][tr],2),np.tile(d["trajectory_id"][tr],2),
              np.r_[d["source_id"][tr],d["target_id"][tr]])
    x=np.column_stack((z,st[:,None]==np.arange(1,len(support))))
    for pattern in np.unique(support.T,axis=0):
        genes=np.flatnonzero(np.all(support.T==pattern,axis=1))
        if not pattern.any():
            compare(w["initial_reader"][:,genes],0,"unsupported reader slope")
            continue
        rows=np.flatnonzero(pattern[st])
        weight=q[rows]/q[rows].sum()
        xx=x[rows]; yy=y[np.ix_(rows,genes)]
        xm,ym=weight@xx,weight@yy
        sx=np.sqrt(weight@(xx-xm)**2)
        sx[sx<1e-8]=1.
        sx*=np.sqrt(xx.shape[1])
        xx=(xx-xm)/sx
        coef=np.linalg.solve(xx.T@(weight[:,None]*xx)+.1*np.eye(xx.shape[1]),xx.T@(weight[:,None]*(yy-ym)))
        coef=coef/sx[:,None]
        b=ym-xm@coef
        compare(w["initial_reader"][:,genes],coef[:8],"initial train-only RNA slope")
        compare(w["initial_intercept"][:,genes],np.vstack((b,b+coef[8:])),"initial train-only background intercepts")


def scores(d,w,p,summary,reference):
    # The previously verified direct baseline has the same input, outcome,
    # schedule, train/validation split and penalty grid. Reindex by H2 lineage.
    prev={(i,j):n for n,(i,j) in enumerate(zip(reference["first"],reference["last"]))}
    ix=[prev[(i,j)] for i,j in zip(p["first"],p["last"])]
    for key,old in (("direct_rna","direct_rna"),("common_rna","common")):
        compare(p[key],reference[old][ix],key+" identity vs prior strong baseline",2e-7)
    nrecords=0
    for n,study in enumerate(w["studies"]):
        axes=w["support"][n]
        for role in ("val","test"):
            rr=(p["background_id"]==study) & (p["split"]==role)
            for name,rec in summary["by_study"][study][role].items():
                target="mid_rna" if name.endswith("_mid_rna") else "end_rna"
                a=p[name][rr][:,axes]
                ok=np.isfinite(a).all(1)
                if "_swap_" in name:
                    np.testing.assert_array_equal(ok,p["donor_window"][rr]>=0)
                else:
                    require(ok.all(),"missing supported endpoint")
                require(int(ok.sum())==rec["n"],"pool score denominator")
                by,macro=pool_rmse(a,p[target][rr][:,axes],p["group_id"][rr])
                require(set(by)==set(rec["by_pool"]),"pool coverage")
                for g,val in by.items():
                    compare(rec["by_pool"][g],val,"culture RMSE",1e-7)
                if by:
                    compare(rec["macro"],macro,"macro RMSE",1e-7)
                nrecords+=1
    return nrecords


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ("static","parent","edges","out"):
        cli.add_argument("--"+k,type=Path,required=True)
    cli.add_argument("--device",default="cuda")
    cli.add_argument("--batch",type=int,default=16)
    args=cli.parse_args()
    s=json.loads((args.out/"summary.json").read_text(encoding="utf8"))
    parent_meta=json.loads((args.edges.parent/"summary.json").read_text(encoding="utf8"))
    require(s["parent_hash"]==parent_meta["parent_hash"]==TABULA_SHA,"different frozen encoders")
    require(s["edge_features_hash"]==hashlib.sha256(args.edges.read_bytes()).hexdigest(),"temporal source signature")
    require(s["full_batch"] and (s["seed"],s["rank"],s["warm_steps"],s["branch_steps"],s["ramp_steps"],s["lr"])
            ==(406,8,60,120,30,.002),"training budget and seed")
    from src.world.training import read,file_hash
    require(file_hash(args.static)==s["static_archive_hash"]==read(args.parent,"cpu")["archive_hash"],"static bank hash")
    d,p,w,bags=(archive(q) for q in (args.edges,args.out/"predictions.npz",args.out/"weights.npz",args.out/"static.npz"))
    source=geometry(bags,w,args.static,d["feature_names"])
    source.update(check_static_values(args.static,args.parent,bags["row"],bags["z"],args.device))
    arr=temporal(d,w,p,s)
    reader_initial(d,w,arr)
    receipt={"verified":True,"static":source,"endpoint_features_sha256":s["edge_features_hash"],
             "frozen_encoder_sha256":TABULA_SHA,"gradient_chain_rule":gradients(d,w,s,arr,args.device),
             "H2_windows":len(p["first"]),"macro_records":scores(d,w,p,s,archive(args.edges.parent/"predictions.npz")),
             "interpretation":"The gradient contrast acts on a learned 24-to-8 population projection and shared transition. RNA targets are population means in log1p(CP10k)."}
    (args.out/"joint_verification.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf8")
    print(json.dumps(receipt),flush=True)


if __name__=="__main__":
    main()
