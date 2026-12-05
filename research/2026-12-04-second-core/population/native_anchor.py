"""Follow-up with a measured RNA reference and identical zero-allowed gains."""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from native_pretrain import ROOT
from native_temporal import cache,step,take
from src.world import training
from src.world.data import Archive,GeneStats
from src.world.model import decoded_rna_mean
from src.drug.model import ConditionedExperiment
from forecast import kpred,avg


def main():
    a=Archive(ROOT/"large/temporal/edges.npz","endpoint")
    p=training.read("tabula-parent.pt")
    m=ConditionedExperiment(training.load_world(p,"cuda"),None,"pretreatment").eval().requires_grad_(False)
    stats=GeneStats(**p["stats"]);store={};scores={};selected={}
    W=np.array([s[j:j+2] for s in a.trajectories for j in range(len(s)-1)])
    x,y=W.T;names=a.data["background_id"][x];hours=a.data["source_time_hours"][x]
    with torch.no_grad():
        state,labels,cond,sched=cache(m,a,stats)
        packs={}
        for arm in ("open","direct"):
            m.world.transition.load_state_dict(torch.load("pretrained-"+arm+".pt",weights_only=True))
            chunks=defaultdict(list)
            for group in np.array_split(np.arange(len(W)),1+len(W)//24):
                i,j=x[group],y[group];s=take(state,i)
                mid=step(m,s,cond,sched,i)
                end=step(m,mid,cond,sched,j) if arm=="open" else step(m,s,cond,sched,i,j)
                for k,ss in (("origin",s),("end",end)):
                    chunks[k].append(stats.inverse(decoded_rna_mean(m.world,ss)).cpu().numpy())
            packs[arm]={k:np.concatenate(v) for k,v in chunks.items()}
    for panel in ("Cuomo","Jerber"):
        d=np.load(panel+"-features.npz")
        row={(g,int(t)):i for i,(g,t) in enumerate(zip(d["ids"],d["time"]))}
        errs=defaultdict(lambda:defaultdict(list))
        for t in np.unique(hours[names==panel]):
            iw=np.flatnonzero((names==panel)&(hours==t))
            ii=np.array([row[g,int(t)] for g in a.data["trajectory_id"][x[iw]]])
            jj=np.array([row[g,int(tt+h)] for g,tt,h in zip(a.data["trajectory_id"][y[iw]],a.data["source_time_hours"][y[iw]],a.data["elapsed_hours"][y[iw]])])
            X=d["mean"][ii];Z=d["q"][ii];Y=d["mean"][jj]
            groups=d["group"][ii];spl=d["split"][ii]
            train,val,test=[np.flatnonzero(spl==s) for s in ("train","val","test")]
            mask=a.data["source_observed"][x[iw[0]]]
            allrows=np.arange(len(iw))
            options=dict(kpred([X,Z],Y,train,allrows))
            options["common"]=np.broadcast_to(Y[train].mean(0),Y.shape)
            def mse(pr,sel):
                return avg(((pr[sel]-Y[sel])**2).mean(1),groups[sel])
            direct=min(options,key=lambda k:mse(options[k],val))
            reference=options[direct]; predictions={"strong direct":reference}
            origin=packs["open"]["origin"][iw][:,mask]
            own=packs["open"]["end"][iw][:,mask]
            directions={"origin alone":origin,
                        "native open increment":own-origin,
                        "native direct increment":packs["direct"]["end"][iw][:,mask]-origin}
            choices={"strong direct":direct}
            for name,delta in directions.items():
                dev=(delta-delta[train].mean(0))
                grid=[0.,.125,.25,.5,1.,2.]
                coefficient=min(grid,key=lambda k:mse(reference+k*dev,val))
                choices[name]=coefficient
                predictions["strong + "+name]=reference+coefficient*dev
            predictions["origin RNA + native decoded increment"]=X+own-origin
            selected[str((panel,int(t)))]=choices
            tag=panel+"/"+str(t)
            for k,pr in predictions.items():
                loss=((pr[test]-Y[test])**2).mean(1)
                for g,v in zip(groups[test],loss):errs[k][g].append(float(v))
                store[tag+"/"+k]=pr[test]
            store[tag+"/truth"]=Y[test];store[tag+"/group"]=groups[test]
        scores[panel]={k:float(np.sqrt(np.mean([np.mean(v) for v in gg.values()]))) for k,gg in errs.items()}
    np.savez_compressed("native-anchors.npz",**store)
    Path("native-anchors.json").write_text(json.dumps(dict(validation=selected,rmses=scores),indent=2))
    print(scores)


if __name__=="__main__": main()
