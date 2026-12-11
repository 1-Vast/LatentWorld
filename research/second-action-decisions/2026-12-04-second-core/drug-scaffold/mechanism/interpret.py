"""Independent check of direction reproducibility and actual target-specific differences at held scaffolds."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

def main():
    q=np.load("reporters.npz");d=np.load("../screen.npz");p=np.load("mechanism-predictions.npz")
    cells=np.unique(d["cell"]);ids=np.array([[np.flatnonzero((d["cell"]==c)&(d["drug"]==k))[0] for k in q["drug"]] for c in cells])
    y=d["y"][ids];fold=d["fold"][ids[0]];z=q["rna"];cycle=q["cycle"];own=[];other=[];unique=[];switch=[];direction={}
    methods=("64-gene raw KRR","raw KRR","raw extra trees","activity only","activity and residual direction","cell-cycle")
    for f in np.unique(fold):
        test=np.flatnonzero(fold==f);train=np.flatnonzero(fold!=f);a=z[train].mean(1);scale=np.maximum(a.std(0),.04)
        # Use the average effect across the two training cell backgrounds for this descriptive reproducibility calculation.
        x=a/scale;x=x-x.mean(0);targets=np.column_stack([y[:,train].mean(0),cycle[train,:,:2].mean(1)])
        targets-=targets.mean(0);ax=x.T@np.linalg.solve(x@x.T/x.shape[1]+np.eye(len(x)),targets);u=np.linalg.qr(ax,mode="reduced")[0]
        t=z[test]/scale;res=t-(t@u)@u.T;n=np.linalg.norm(res,axis=2);v=res/np.maximum(n[:,:,None],1e-12)
        corr=v[:,0]@v[:,1].T
        for i in range(len(test)):
            peers=np.flatnonzero(np.arange(len(test))!=i);other_ix=peers[np.argsort(abs(n[peers,1]-n[i,1]))[:3]]
            own.append(corr[i,i]);other.append(np.mean(corr[i,other_ix]));unique.append(q["drug"][test[i]])
        gold=y[0,test]-y[1,test];switch.append(bool(np.argmin(y[0,test])!=np.argmin(y[1,test])))
        for m in methods:
            first=p[cells[0]+"/"+str(f)+"/"+m];second=p[cells[1]+"/"+str(f)+"/"+m]
            pred=first-second
            direction.setdefault(m,[]).append(float(spearmanr(gold,pred).statistic) if np.ptp(pred)>1e-10 else None)
    own=np.array(own);other=np.array(other)
    ranked={m:dict(per_fold=values,mean=float(np.mean([v for v in values if v is not None])) if any(v is not None for v in values) else None) for m,values in direction.items()}
    out=dict(unique_drugs=len(set(unique)),own_orthogonal_direction_cosine_mean=float(own.mean()),
             different_drug_matched_on_residual_amplitude_cosine_mean=float(other.mean()),greater_own=int(np.sum(own>other)),
             fraction_unique_winners_different=switch,rank_correlation_for_which_target_is_more_sensitive=ranked,
             correlation_K562_Score_with_shared_2line_potency=float(spearmanr(cycle[:,:,:2].mean(axis=(1,2)),y.mean(0)).statistic),
             correlation_K562_Score_with_target_difference=float(spearmanr(cycle[:,:,:2].mean(axis=(1,2)),y[0]-y[1]).statistic))
    Path("interpret.json").write_text(json.dumps(out,indent=2));np.savez_compressed("interpret.npz",drug=unique,own=own,matched=other)
    print({m:out[m] for m in ('unique_drugs','own_orthogonal_direction_cosine_mean','different_drug_matched_on_residual_amplitude_cosine_mean','greater_own')})

if __name__=="__main__":main()
