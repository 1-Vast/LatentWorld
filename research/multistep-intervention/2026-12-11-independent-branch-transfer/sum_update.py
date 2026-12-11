"""SUM-seq endpoint-conditioned donor exchange with disjoint, equal-size resting aliquots."""
import argparse
import csv
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np


def sorted_cells(ids):
    ids=np.asarray(ids).astype(str)
    if len(set(ids))!=len(ids):
        raise ValueError("Resting cell IDs must be unique within the registered well")
    return np.array(sorted(range(len(ids)),key=lambda i:(sha256(ids[i].encode("utf8")).digest(),ids[i])),int)


def resting_aliquots(cells,te,hs):
    pairs={}
    ns=[]
    for h in hs:
        counts=[len(cells[d,h,0][0]) for d in te]
        k=min(counts)//2
        if k<1:
            raise ValueError(f"No equal disjoint resting halves for history {h} in donors {te}")
        for d in te:
            ids,y=cells[d,h,0]
            order=sorted_cells(ids)[:2*k]
            ix=np.stack((order[::2],order[1::2]))
            if len(np.unique(ix))!=2*k or len(ids)!=len(y):
                raise ValueError("Non-disjoint or incorrectly registered resting halves")
            pairs[d,h]=(ix,np.asarray(y)[ix])
        ns.append(k)
    return pairs,np.array(ns)


def group_scores(y,pred,fold,metric,site,rows):
    # y[person,rotation,context,feature], pred[method,condition,person,rotation,context,feature]
    condition=("open","own","swap")
    for m,method in enumerate(fold["methods"]):
        p=pred[m]
        loss=np.mean((p-y[None])**2,axis=-1)
        np.testing.assert_allclose(p[1,::-1],p[2],atol=1e-9)
        # For two reciprocal queries, exchange cost equals alignment of predicted and actual donor gaps.
        alignment=np.mean((p[1,0]-p[1,1])*(y[0]-y[1]),axis=-1)
        np.testing.assert_allclose(np.mean(loss[2]-loss[1],axis=0),alignment,atol=1e-10,rtol=1e-7)
        for d,person in enumerate(fold["test_donors"]):
            for rotation in range(2):
                for h,context in enumerate(site):
                    for a,info in enumerate(condition):
                        rows.append((fold["scheme"],fold["number"],fold["train_donor"],person,
                                     fold["test_donors"][1-d],rotation,metric,context,method,info,float(loss[a,d,rotation,h])))


def analyze(api,cells,donors,histories,train,hs,complete,scheme,number,out,rows):
    te=tuple(i for i in range(len(donors)) if i!=train)
    # Removing keys, rather than only zeroing their weights, makes both exclusions explicit.
    permitted={i:v for i,v in cells.items() if i[0]==train and (i[2]==0 or i[1] in complete)}
    cuts=api.cutpoints(permitted,[train],complete)
    X,D=api.profile(permitted,[train],complete,cuts)
    models=api.fit_methods(X,D,complete)
    names=list(models)+["schedule_mean"]
    if not names or len(names)!=len(set(names)):
        raise ValueError("No identifiable fitted methods")
    blocks,counts=resting_aliquots(cells,te,hs)
    observed=np.stack([np.stack([np.stack([api.cdf(y,cuts) for y in blocks[d,h][1]])
                                for h in hs],axis=1) for d in te])
    # Axes here are held donor, rotation, history, CDF coordinate. The same 2K source cells
    # serve both rotations; each individual prediction and its empirical control are disjoint.
    open_x=np.broadcast_to(X[hs],observed.shape)
    states=np.stack((open_x,observed,observed[::-1]))
    predictions=np.empty((len(names),*states.shape))
    archives={}
    for i,(method,model) in enumerate(models.items()):
        for position in np.ndindex(states.shape[:-1]):
            predictions[(i,*position)]=np.asarray(model.branch(states[position])).reshape(-1)
        archives.update({f"fit_{i}_{key}":v for key,v in vars(model).items() if v is not None})
    schedule=np.stack([D[complete.index(h)] if h in complete else D.mean(0) for h in hs])
    predictions[-1]=np.broadcast_to(schedule,states.shape)
    # Replay both counterfactual queries from precisely the same encoded state.
    model=models["flow_future"]
    encoded=model.encode(states)
    starts=(encoded,0.,np.zeros_like(encoded))
    r0=model.read(model.advance(starts,0,1.))
    r1=model.read(model.advance(starts,1,1.))
    twice=model.read(model.advance(model.advance(starts,1,.5),1,.5))
    np.testing.assert_allclose(r1-r0,predictions[names.index("flow_future")],atol=1e-10)
    np.testing.assert_allclose(twice,r1,atol=1e-10)
    archives.update(flow_future_state=encoded,flow_future_rest=r0,flow_future_stimulated=r1)
    if not np.isfinite(predictions).all():
        raise ValueError("Nonfinite test response prediction")

    # No test positive-arm values were used to build a state, calibrate a threshold or fit a model.
    positive=np.stack([[api.cdf(cells[d,h,1][1],cuts) for h in hs] for d in te])
    score_control=observed[:,::-1]
    truth=positive[:,None]-score_control
    remaining=[h for h in range(len(histories)) if h not in complete]
    fold=dict(scheme=scheme,number=number,train_donor=str(donors[train]),test_donors=[str(donors[d]) for d in te],
              histories=[str(histories[h]) for h in hs],excluded_positive_histories=[str(histories[h]) for h in remaining],
              complete_train_histories=[str(histories[h]) for h in complete],methods=[str(n) for n in names],
              K=counts.tolist(),rest_n=[[len(cells[d,h,0][0]) for h in hs] for d in te],
              stimulated_n=[[len(cells[d,h,1][0]) for h in hs] for d in te])
    group_scores(truth,predictions,fold,"branch",fold["histories"],rows)
    pairset=list(combinations(range(len(hs)),2))
    i,j=np.array(pairset,int).T
    double_y=np.take(truth,i,axis=2)-np.take(truth,j,axis=2)
    double_p=np.take(predictions,i,axis=4)-np.take(predictions,j,axis=4)
    pairs=[fold["histories"][a]+"__"+fold["histories"][b] for a,b in pairset]
    group_scores(double_y,double_p,fold,"history_by_suffix",pairs,rows)
    for di,d in enumerate(te):
        for hi,h in enumerate(hs):
            ix=blocks[d,h][0]
            archives[f"rest_indices_{di}_{hi}"]=ix
            archives[f"rest_ids_{di}_{hi}"]=np.asarray(cells[d,h,0][0]).astype(str)[ix]
    folder=out/scheme
    folder.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(folder/f"fold_{number:02d}.npz",**archives,methods=np.asarray(names,str),
                        train_index=train,test_index=te,scored_history=hs,complete=complete,K=counts,cuts=cuts,
                        X=X,D=D,observed_rest=observed,model_inputs=states,stimulated=positive,
                        score_rest=score_control,truth=truth,predictions=predictions,pair_indices=pairset,
                        truth_double=double_y,pred_double=double_p,fit_cells=np.array(sorted(permitted),int))
    return fold


def summarize(rows):
    # Both directions and overlapping outer models contribute to one risk per donor/context.
    losses={}
    for scheme,_,_,person,_,_,metric,context,method,info,value in rows:
        losses.setdefault((scheme,metric,method,info),{}).setdefault((person,context),[]).append(value)
    donor_mse={}
    macro={}
    for (scheme,metric,method,info),by in losses.items():
        nested={}
        for (person,context),values in by.items():
            nested.setdefault(person,[]).append(np.mean(values))
        people={p:float(np.mean(a)) for p,a in nested.items()}
        donor_mse.setdefault(scheme,{}).setdefault(metric,{}).setdefault(method,{})[info]=people
        macro.setdefault(scheme,{}).setdefault(metric,{}).setdefault(method,{})[info]=float(np.sqrt(np.mean(list(people.values()))))
    differences={}
    for scheme,metrics in donor_mse.items():
        for metric,models in metrics.items():
            for method,measure in models.items():
                r=differences.setdefault(scheme,{}).setdefault(metric,{}).setdefault(method,{})
                for other in ("open","swap"):
                    gain={p:measure[other][p]-measure["own"][p] for p in measure["own"]}
                    r[other+"_minus_own_mse"]=dict(mean=float(np.mean(list(gain.values()))),by_donor=gain)
    return macro,donor_mse,differences


def main(panel,out):
    import sum_flow as api
    donors,histories,cells=api.load_panel(panel)
    if len(donors)!=3 or len(histories)!=6:
        raise ValueError("Protocol expects three donors and six histories")
    rows,folds=[],[]
    all_h=list(range(len(histories)))
    num=0
    for d in range(len(donors)):
        folds.append(analyze(api,cells,donors,histories,d,all_h,all_h,"seen",d,out,rows))
        for pair in combinations(all_h,2):
            complete=[h for h in all_h if h not in pair]
            folds.append(analyze(api,cells,donors,histories,d,list(pair),complete,"leave_two_positive",num,out,rows))
            num+=1
    cols=("scheme","fold","train_donor","test_donor","swap_donor","input_half","metric","context","method","information","mse")
    with (out/"scores.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(cols)
        writer.writerows(rows)
    macro,donor_mse,paired=summarize(rows)
    summary=dict(macro_rmse=macro,by_donor_mse=donor_mse,paired=paired,folds=folds,panel_sha256=sha256(panel.read_bytes()).hexdigest(),
                 information="All fits and thresholds use exactly one independent training donor. Within each test "
                             "donor/history pair use K resting cells to condition, a disjoint K to score, then reverse. "
                             "The exchange uses the other held donor's same-history K cells. Open uses only "
                             "the training donor's history-specific resting template. The full stimulated well "
                             "and the same held-out resting half define the identical target for all methods.",
                 aggregation="Mean cell-functional MSE within donor/query, average rotations and models within "
                             "donor/history or donor/history-pair, then equal contexts within each donor, equal "
                             "donors, square root. Positive comparison MSE differences favor own resting information. "
                             "Overlapping splits do not create more biological replicates.",
                 scope="Both wells were measured four hours after the intervention decision. This is conditional "
                       "completion of a parallel population response. Cell splitting controls shared measurement "
                       "noise but not batch or common-well effects; no cell is matched across actions.")
    (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    main(args.panel,args.out)
