"""Within-protocol exact randomization, decision floors, and measurement-limited rescoring."""
from pathlib import Path
import itertools,json,pickle
import numpy as np
from data import busch,split
from model import first,metrics,loss
from experiment import OUT,fit,dump


def mean_scores(truth,pred):
    values=[metrics(y,p) for y,p in zip(truth,pred)]
    return {k:float(np.mean([r[k] for r in values])) for k in values[0]}


def joint_permutations(protocol):
    blocks=[np.flatnonzero(protocol==u) for u in np.unique(protocol)]
    for p in itertools.product(*(itertools.permutations(b) for b in blocks)):
        index=np.arange(len(protocol))
        for b,v in zip(blocks,p):index[b]=v
        yield index


def partial_middle(d,tr,he,y,h,b,k):
    prior=first(d,tr,he)
    innovation=d.delta[he]-prior
    # Training-only variance within first protocols ranks candidate marker genes.
    within=d.delta[tr]-np.stack([d.delta[tr[d.protocol[tr]==d.protocol[t]]].mean(0) for t in tr])
    rank=np.argsort(-within.var(0),kind="stable")[:k]
    posterior=prior.copy()
    posterior[:,rank]+=innovation[:,rank]
    return h.predict(posterior),rank


def main():
    d=busch();tr,he=split(d);protocol=d.protocol[he]
    lock=json.loads((OUT/"lock.json").read_text())
    target=json.loads((OUT/"summary.json").read_text())
    out={}; arrays={}
    # A sensitivity to optional observations, defined after the primary scores were unblinded.
    for label,y,ry in (("primary",d.y,d.repy),("dose_series",d.area,d.area_rep)):
        h=pickle.loads((OUT/"weights"/(label+"_mixed.pkl")).read_bytes())
        point=first(d,tr,he)
        measured=h.predict(d.delta[he]);forecast=h.predict(point)
        oracle_summary=mean_scores(y[he],measured)
        perms=[]
        for arr in joint_permutations(protocol):
            assert np.array_equal(forecast,forecast[arr])
            perms.append(mean_scores(y[he],measured[arr]))
        pval={k:sum(v[k]<=oracle_summary[k]+1e-10 for v in perms)/len(perms) for k in ("regret","pair_regret","branch")}
        # Restricting action rules to one common decision per protocol imposes a hard sample-level minimum.
        floors=[];margins=[]; per_source=[]
        for pos,i in enumerate(he):
            same=np.flatnonzero(protocol==protocol[pos])
            if pos==same[0]:
                mat=y[he[same]]
                floors.append(dict(protocol=str(protocol[pos]),n=len(same),
                    min_group_regret=float(np.mean(mat.max(1))-np.max(mat.mean(0)))))
            a=np.argsort(-y[i]); margin=y[i,a[0]]-y[i,a[1]]; margins.append(float(margin))
            others=np.flatnonzero((protocol==protocol[pos])&(np.arange(len(he))!=pos))
            biological=np.mean([np.mean((d.delta[i]-d.delta[he[j]])**2) for j in others])
            repeat=list(itertools.combinations(d.reps[i],2))
            noise=np.mean([np.mean((l-r)**2) for l,r in repeat])
            per_source.append(dict(clone=d.ids[i],n_rna=len(d.reps[i]),rna_distance_to_matched_clone=float(np.sqrt(biological)),
                rna_replicate_distance=float(np.sqrt(noise)),margin=margin,
                predicted_action=d.acts[np.argmax(forecast[pos])],actual_best=d.acts[a[0]]))
        minloss=sum(r["n"]*r["min_group_regret"] for r in floors)/len(he)
        assert abs(minloss-target[label]["metrics"]["mixed"]["test_protocol_hindsight"]["regret"])<1e-9
        # Select strength and RNA-gene budget solely in inner training. Retain post-hoc status explicitly.
        budgets=(0,8,32,128,len(d.genes));strength=(0.,.1,.25,.5,.75,1.)
        development={(k,s):[] for k in budgets for s in strength}
        for i in tr:
            inner=tr[tr!=i]
            base=y[inner].mean(0)
            sub=fit(d,inner,y,base,"mixed",lock["lanes"]["mixed"])
            for k in budgets:
                p,_=partial_middle(d,inner,[i],y,sub,base,k)
                for s in strength:development[k,s].append(loss(y[i],base+s*(p[0]-base)))
        pick=min(development,key=lambda k:(np.mean(development[k]),k))
        heldscore={};base=y[tr].mean(0)
        for k in budgets:
            p,genes=partial_middle(d,tr,he,y,h,base,k)
            arrays[label+"_"+str(k)]=p
            heldscore[str(k)]=mean_scores(y[he],p)
        p=arrays[label+"_"+str(pick[0])]
        calibrated=base+pick[1]*(p-base)
        arrays[label+"_cal"]=calibrated
        difference=[x["rna_distance_to_matched_clone"]-x["rna_replicate_distance"] for x in per_source]
        out[label]=dict(permutations=len(perms),permutation_p=pval,permutation_mean={k:float(np.mean([v[k] for v in perms])) for k in perms[0]},
            unit=per_source,protocol_minima=floors,deterministic_regret_floor=float(minloss),selected_budget=int(pick[0]),selected_strength=pick[1],
            exploratory_corrected=mean_scores(y[he],calibrated),measured_gene_budgets=heldscore,
            replicate_distance_smaller=sum(v>0 for v in difference),median_functional_top2_gap=float(np.median(margins)))
    np.savez_compressed(OUT/"diagnostic_predictions.npz",**arrays)
    dump("diagnostics.json",out)
    print([(k,s["permutation_p"],s["selected_budget"],s["selected_strength"],s["exploratory_corrected"]) for k,s in out.items()])

if __name__=="__main__":main()
