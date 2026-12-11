"""Action identity and independent-well checks for the frozen measured-state readout."""
import json
import sys
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np
import pyreadr
from experiment import HOME, BASE, AMP, external, working, dump
from readout import Fit, regret, tie_mask, stage_reference, by_origin

TRACK=("shared","origin","same_observed","old_direct","old_direct_full","own","swap","whole","skip")


def average_scores(records):
    if not records:
        return {}
    out={}
    for key in records[0]:
        if key not in {"id","stage"}:
            vals=np.array([r[key] for r in records])
            out[key]=float(by_origin(vals,np.array([r["id"] for r in records]),
                                np.array([r["stage"] for r in records])).mean())
    return out


def twogroup(p,q,ya,yb,a,b):
    ab=[a,b]
    u=ya[ab]; v=yb[ab]
    qa=tie_mask(p[ab]); qb=tie_mask(q[ab])
    return dict(regret=float((max(u)-u@qa+max(v)-v@qb)/2),
                both=float((qa@(u==max(u)))*(qb@(v==max(v)))),
                direction=float((qa@(u==max(u))+qb@(v==max(v)))/2))


def technical():
    out={}; decisions={}
    for d in external():
        if not d.name.startswith("CHLA9"): continue
        data=np.load(HOME/"predictions"/(d.name+".npz"))
        ix,sw=data["ix"],data["swapped"]
        decision_file=[]
        for i in sorted(set(ix)):
            h=np.flatnonzero(ix==i)
            assignments={}
            for k in TRACK:
                scores=data[k][h].mean(0)
                votes=Counter(str(d.actions[int(x)]) for x in np.argmax(data[k][h],axis=1))
                assignments[k]=dict(average_score_pick=[str(d.actions[j]) for j in np.flatnonzero(tie_mask(scores))],fold_votes=dict(votes),
                                    mean_fold_regret=float(regret(data["y"][h],data[k][h]).mean()))
            decision_file.append(dict(lineage=str(d.ids[i]),stage=str(d.stage[i]),real=[str(d.actions[j]) for j in np.flatnonzero(tie_mask(d.y[i]))],
                                    replicate_real=[str(d.actions[np.argmax(d.rep[i,:,j])]) for j in range(3)],decisions=assignments))
        decisions[d.name]=decision_file
        reverse={(a,b):k for k,(a,b) in enumerate(zip(ix,sw))}
        obs=[];keys=set();support=set()
        for k,(i,j) in enumerate(zip(ix,sw)):
            if i>=j:continue
            h=reverse[(j,i)]
            for rr in range(3):
                before=[t for t in range(3) if rr!=t]
                prior=d.rep[[i,j]][:,:,before]
                winners=np.argmax(prior,axis=1)
                if (np.sum(np.isclose(prior,prior.max(1,keepdims=True),atol=1e-10,rtol=0),axis=1)!=1).any():continue
                if (winners[:,0]!=winners[:,1]).any() or winners[0,0]==winners[1,0]:continue
                a,b=winners[:,0]; keys.add((int(i),int(j)));support.update([str(d.ids[i]),str(d.ids[j])])
                ya,yb=d.rep[i,:,rr],d.rep[j,:,rr]
                v=dict(id=str(d.ids[i])+"+"+str(d.ids[j]),stage=str(d.stage[i]),
                       full_confirm=float(np.argmax(ya)==a and np.argmax(yb)==b and (ya==ya.max()).sum()==1 and (yb==yb.max()).sum()==1),
                       pair_confirm=float(ya[a]>ya[b] and yb[b]>yb[a]))
                for tag in TRACK:
                    for metric,val in twogroup(data[tag][k],data[tag][h],ya,yb,a,b).items():
                        v[tag+"_"+metric]=val
                obs.append(v)
        out[d.name]=dict(rotations=len(obs),contexts=len(keys),lineages=sorted(support),
                         full_confirm_count=sum(x["full_confirm"] for x in obs),pair_confirm_count=sum(x["pair_confirm"] for x in obs),
                         lineage_pair_equal=average_scores(obs))
    dump("technical.json",out)
    dump("menus.json",decisions)


def cross_screen():
    sys.path.insert(0,str(AMP))
    from data import historical
    from readout import Panel
    with working(AMP):
        b,tr,te,_=historical()
    names=["D13","D4","E2"]; g=np.array([list(b.ids).index(x) for x in names])
    assert set(g)<=set(te) and len(set(b.prefix[g]))==1
    d=Panel("Busch",b.ids,b.prefix,b.start,b.middle,b.y,b.rep,b.acts)
    f=Fit(d,tr);spec=json.loads((HOME/"lock.json").read_text())["selected"]
    common=stage_reference(f.y,d.stage[g],f.stages)
    pred={"shared":common}
    for tag,lane in [("own","readout"),("origin","origin"),("same_observed","same_observed")]:
        pred[tag]=f.predict(d.start[g],d.mid[g],d.stage[g],spec[lane],lane)
    idx_path=BASE/"lcw_switch50_20261203.eNV2CA/panscreen.rds"
    dr=pyreadr.read_r(str(idx_path))[None]
    rows=dr[(np.abs(dr.Dose.astype(float)-.1)<1e-6)&dr.Name.isin(d.actions)]
    initial=np.stack([rows[(rows.CellLine==name)&(rows.Treatment=="Vemurafenib")].set_index("Name").loc[d.actions].Toxicity.values for name in names])
    repeat=d.rep[g]; obs=[]; menu=[]; npgs=defaultdict(list)
    for i,j in combinations(range(len(g)),2):
        ij=np.array([i,j]); h=g[ij]; swap=d.start[h]+(d.mid[h[::-1]]-d.start[h[::-1]])
        swapped=f.predict(d.start[h],swap,d.stage[h],spec["readout"],"readout")
        routes={k:val[ij] for k,val in pred.items()};routes["swap"]=swapped
        forward=initial[[i,j]]
        outcome=[repeat[[i,j],:,0],repeat[[i,j],:,1],repeat[[i,j]].mean(2)]
        winner=[str(d.actions[int(np.argmax(q))]) for q in forward]
        final=[str(d.actions[int(np.argmax(q))]) for q in outcome[2]]
        menu.append(dict(pair=[names[i],names[j]],discovery=winner,follow=final,regret={k:float(regret(outcome[2],p).mean()) for k,p in routes.items()}))
        for a,bidx in combinations(range(len(d.actions)),2):
            if np.prod(np.sign(forward[:,a]-forward[:,bidx]))!=-1: continue
            for rr,test in enumerate(outcome):
                sg=np.sign(forward[:,a]-forward[:,bidx])
                ot=np.sign(test[:,a]-test[:,bidx])
                v=dict(id=names[i]+"+"+names[j],stage="Vemurafenib",replicate=rr,
                       pair_confirm=float((sg==ot).all()))
                for tag,p in routes.items():
                    for metric,val in twogroup(p[0],p[1],test[0],test[1],a,bidx).items():v[tag+"_"+metric]=val
                obs.append(v)
        npgs["n"].append(sum(r["id"]==names[i]+"+"+names[j] and r["replicate"]==2 for r in obs))
    scores=[average_scores([{k:v for k,v in r.items() if k!="replicate"} for r in obs if r["replicate"]==rr]) for rr in range(3)]
    out=dict(clones=names,training=np.array(b.ids)[tr].tolist(),discovery_screen_by_clone={k:int(rows[rows.CellLine==k].Screen.iloc[0]) for k in names},full_menus=menu,
             eligible_pairwise_per_clone_pair=npgs["n"],observed_matching_directions=[int(sum(r["pair_confirm"] for r in obs if r["replicate"]==rr)) for rr in range(3)],
             summary_by_repeat=scores)
    np.savez_compressed(HOME/"predictions"/"Busch_screens.npz",first=initial,rescreen=repeat,ids=g,**pred)
    dump("cross_screen.json",out)


if __name__=="__main__":
    technical()
    cross_screen()
