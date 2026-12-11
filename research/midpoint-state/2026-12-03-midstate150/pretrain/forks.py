"""From a fresh native RNA encoder, actually compose two shared steps at 24h and 48h."""
from pathlib import Path
import argparse
import itertools
import numpy as np
import torch

from native import restore, dump


def experiment(archive, checkpoint, train, test, mode, out, steps):
    torch.manual_seed(93)
    net,_,ck=restore(checkpoint)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    for p in net.transition.parameters():
        p.requires_grad_(True)
    data=np.load(archive)
    lookup={s:j for j,s in enumerate(ck["symbols"])}
    cols=np.array([lookup[s] for s in data["genes"]])
    assert len(set(cols)) == len(cols)
    corpus=torch.as_tensor(data["x"],dtype=torch.float32,device="cuda")
    x=corpus.new_zeros((len(corpus),1,len(ck["genes"])))
    x[:,0,cols]=((corpus-ck["mu"].cuda()[cols])/ck["sd"].cuda()[cols]).clamp(-8,8)
    mask=torch.zeros_like(x,dtype=torch.bool);mask[:,:,cols]=True
    # Encoder + scale are immutable. This cache contains per-row measurements, and fitting indexes train rows only.
    with torch.no_grad():
        z=net.normalize(net.encoder(x,mask)[0])
    rows={(str(t),int(h),int(r),int(a),int(b)):i for i,(t,h,r,a,b) in enumerate(zip(*[data[k] for k in ["tag","dt","rep","a","b"]]))}
    def table(reps, all_arms):
        return np.array([[rows["Pol",0,r,0,0],rows["Pol",24,r,0,a],rows["RP",24,r,a,b],a,b,r]
                         for r in reps for a in [1,2] for b in ([0,1,2] if all_arms else [0,a])])
    def measured(zs):
        return net.decode(zs)[:,0,cols]*ck["sd"].cuda()[cols]
    def advance(zs, a, b=None, second=False, direct=False):
        size=len(zs)
        null=zs.new_zeros(size,1,net.config.action_dim)
        ac=null.clone()
        ix=torch.arange(size,device="cuda")
        if direct:
            ac[ix,0,a]=1.
            ac[ix,0,3+b]=1.
        else:
            actual=b if second else a
            active=actual!=0
            ac[ix[active],0,actual[active]]=1.
        ev=torch.ones(size,dtype=torch.long,device="cuda")
        if second:
            ev=torch.where(b==0,3,torch.where(a==b,2,1))
        s=dict(z=zs,valid=torch.ones(size,1,dtype=torch.bool,device="cuda"),
               context=zs.new_zeros((size,net.config.width)),source_time_hours=zs.new_full((size,),24. if second and not direct else 0.))
        return net.step(s,ac,null,elapsed_hours=zs.new_full((size,),48. if direct else 24.),
                        event=ev,source_kind="pretreatment")["z"]
    def batches(reps, all_arms=False):
        return torch.as_tensor(table(reps,all_arms),device="cuda").T
    o,m,e,a,b,r=batches(train)
    truth_mid,truth_end=corpus[m],corpus[e]
    opt=torch.optim.AdamW(net.transition.parameters(),lr=.001,weight_decay=.01)
    for _ in range(steps):
        p1=advance(z[o],a)
        p2=advance(z[o],a,b,True,True) if mode=="direct" else advance(p1,a,b,True)
        p2_restart=advance(z[m],a,b,True)
        mid=corpus[o]+measured(p1)-measured(z[o])
        end=corpus[o]+measured(p2)-measured(z[o])
        restarted=corpus[m]+measured(p2_restart)-measured(z[m])
        fit=(mid-truth_mid).square().mean()+(end-truth_end).square().mean()+.25*(restarted-truth_end).square().mean()
        # Consecutive pairs share an origin and first action; train directly against their measured branch difference.
        fit=fit+.5*((end[1::2]-end[::2])-(truth_end[1::2]-truth_end[::2])).square().mean()
        opt.zero_grad(set_to_none=True);fit.backward()
        torch.nn.utils.clip_grad_norm_(net.transition.parameters(),2.);opt.step()
    with torch.no_grad():
        train_delta=advance(z[o],a)-z[o]
        means=torch.stack([train_delta[a==act].mean(0) for act in [1,2]])
        tr_end=torch.stack([truth_end[(a==act)&(b==choice)].mean(0) for act in [1,2] for choice in [0,act]])
        o,m,e,a,b,r=batches(test,True)
        p1=advance(z[o],a)
        pred={"mid":corpus[o]+measured(p1)-measured(z[o]),"mid_truth":corpus[m],"truth":corpus[e]}
        if mode=="direct":
            pred["direct"]=corpus[o]+measured(advance(z[o],a,b,True,True))-measured(z[o])
        else:
            d=p1-z[o]
            paths={"open":p1, "skip":z[o]+means[a-1]}
            if len(test)>1:
                perm=np.roll(np.arange(len(test)),1)
                paths["swapped"]=z[o]+d.reshape(len(test),6,1,-1)[perm].reshape_as(d)
            for k,s in paths.items():
                pred[k]=corpus[o]+measured(advance(s,a,b,True))-measured(z[o])
            pred["restart"]=corpus[m]+measured(advance(z[m],a,b,True))-measured(z[m])
            pred["shared_seen_contrast"]=(tr_end[1::2]-tr_end[::2])
        output={k:v.cpu().numpy() for k,v in pred.items()}
    tag=checkpoint.stem+"-"+mode+"-train"+"".join(map(str,train))
    torch.save(net.transition.state_dict(),out/(tag+".pt"))
    np.savez_compressed(out/(tag+".npz"),**output)
    measured=output["truth"].reshape(len(test),2,3,-1)
    def rms(x):
        return np.sqrt(np.mean(x*x,axis=-1)).mean().item()
    scores={}
    for key,arr in output.items():
        if key in ("truth","mid","mid_truth","shared_seen_contrast"):continue
        f=arr.reshape(len(test),2,3,-1)
        ds=np.stack([f[:,0,1]-f[:,0,0],f[:,1,2]-f[:,1,0]],axis=1)
        ys=np.stack([measured[:,0,1]-measured[:,0,0],measured[:,1,2]-measured[:,1,0]],axis=1)
        sw=np.stack([f[:,0,2]-f[:,0,0],f[:,1,1]-f[:,1,0]],axis=1)
        yw=np.stack([measured[:,0,2]-measured[:,0,0],measured[:,1,1]-measured[:,1,0]],axis=1)
        scores[key]=dict(same_first_measured_actions=rms(ds-ys),same_first_unseen_switch=rms(sw-yw),
                         order=rms((f[:,0,2]-f[:,1,1])-(measured[:,0,2]-measured[:,1,1])),
                         end_rmse=rms(f-measured))
    if mode=="open":
        ys=np.stack([measured[:,0,1]-measured[:,0,0],measured[:,1,2]-measured[:,1,0]],axis=1)
        scores["training_mean"]={"same_first_measured_actions":rms(output["shared_seen_contrast"]-ys)}
    return {"train":list(train),"test":list(test),"genes":len(cols),"scores":scores,
            "first_rmse":rms(output["mid"]-output["mid_truth"])}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--archive",type=Path,default=Path("/root/autodl-tmp/lcw_multistream_20261203/reuse/data/mouse.npz"))
    p.add_argument("--run",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--steps",type=int,default=120)
    args=p.parse_args();args.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    results={}
    for weights in ("paired-natural","rna-natural","initial-natural"):
        for mode in ("open","direct"):
            records=[]
            for n in (2,1):
                for train in itertools.combinations(range(3),n):
                    test=sorted(set(range(3))-set(train))
                    records.append(experiment(args.archive,args.run/(weights+".pt"),train,test,mode,args.out,args.steps))
            results[weights+"_"+mode]=records
            dump(args.out/"forks.json",results)
            print(weights,mode,flush=True)
