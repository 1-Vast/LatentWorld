"""Use observed new and total RNA at clan-linked sources from the Qiu HL60 archive."""
import csv
import gzip
import json
from pathlib import Path
import sys

import h5py
import numpy as np
from scipy.sparse import csr_matrix

from experiment import adjust,cosine,ridge


def get_matrix(h,name):
    ds=h[name]
    if hasattr(ds,"shape"): return np.asarray(ds[:],dtype=float)
    a=csr_matrix((ds["data"][:],ds["indices"][:],ds["indptr"][:]),
                 shape=(len(h["obs/_index"]),len(h["var/_index"])))
    return a.toarray()


def read(root):
    with h5py.File(root/"publisher.h5ad") as h:
        names=h["obs/_index"].asstr()[:]
        days=h["obs/__categories/day"].asstr()[:][h["obs/day"][:]].astype(float)
        keys=list(h["layers"]); var=list(h["var"])
        total=get_matrix(h,"layers/total"); new=get_matrix(h,"layers/new")
    wells=[v.split("_")[1] for v in names];lookup={w:i for i,w in enumerate(wells)}
    assert len(lookup)==len(wells)
    leaders={}
    def find(x):
        leaders.setdefault(x,x)
        while leaders[x]!=x:
            x=leaders[x]
        return x
    records=list(csv.DictReader(gzip.open(root/"edges.csv.gz","rt")))
    for r in records:
        a,b=r["source"],r["target"];leaders[find(a)]=find(b)
    pairs=[];miss=0;same=0;good=[]
    for r in records:
        a,b=r["source"],r["target"]
        if a not in lookup or b not in lookup:
            miss+=1;continue
        i,j=lookup[a],lookup[b]; assert abs(days[j]-days[i])==abs(int(r["diff"]))
        if days[i]==days[j]:same+=1;continue
        if days[i]>days[j]: i,j=j,i
        if total[i].sum()<=0 or total[j].sum()<=0 or new[i].sum()<=0:continue
        pairs.append((i,j));good.append(find(a))
    ix=np.unique(np.asarray(pairs))
    return total[ix],new[ix],days[ix],np.searchsorted(ix,pairs),np.array(good),dict(
          cells=len(days),gene_columns=total.shape[1],pairs=len(pairs),components=len(set(good)),library_layers=keys,
          metadata_gene_fields=var,published_edges=len(records),missing_edges=miss,same_day_matched=same,
          source_cells=[names[n] for n in ix],source_days=days[ix].tolist(),label_window_hours_at_sources=1)


def label_direction(source,new,total,tr_cells):
    # Fixed one-hour pulse. A train-only steady-state ratio approximates a gene-specific loss term.
    decay=new[tr_cells].sum(0)/(total[tr_cells].sum(0)+1.)
    n=total[source]; turnover=new[source]-decay*n
    scale=n.sum(1,keepdims=True)
    compositional=turnover-n/scale*turnover.sum(1,keepdims=True)
    return (10000/scale)*compositional/(1+10000*n/scale)


def main(root):
    total,new,day,pairs,groups,metadata=read(root)
    assert total.min()>=0 and new.min()>=0
    x=np.log1p(1e4*total/total.sum(1,keepdims=True));s,t=pairs.T
    start,stop=day[s],day[t]
    schedule=np.column_stack((start/5,(stop-start)/5))
    configs=[(.1,"linear",0),(1.,"linear",0),(10.,"linear",0),(.1,"rbf",0),
             (1.,"rbf",0),(10.,"rbf",0),(.1,"linear",1),(1.,"linear",1),
             (10.,"linear",1),(.1,"rbf",1),(1.,"rbf",1),(10.,"rbf",1)]
    fold_scores=[]; store={};labels=[];diag=[];saved_indexes=[]
    for group in sorted(set(groups)):
        tr=np.where(groups!=group)[0];test=np.where(groups==group)[0];tc=np.unique(pairs[tr])
        assert not np.intersect1d(tc,np.unique(pairs[test])).size
        measured=(new[tc]>0).sum(0)>=2
        ix=np.argsort(-np.where(measured,x[tc].var(0),-np.inf),kind="stable")[:64]
        assert measured[ix].all()
        g=x[:,ix]; origin=g[s]; future=g[t]; delta=future-origin
        b=np.linalg.svd(g[tc]-g[tc].mean(0),full_matrices=False)[2][:8].T
        vel=label_direction(s,new,total,tc)[:,ix]
        newview=np.log1p(1e4*new[s][:,ix]/total[s].sum(1,keepdims=True))
        features=[origin,newview,schedule]
        lookup=lambda blocks,ids:[v[ids] for v in blocks]
        base=ridge(features,delta,tr,lookup(features,test))
        coef=base@b
        # All candidate heads see the exact same source measurements and dates.
        def direct(rows,qu,par):
            l,k,carry=par
            return ridge(features,future-carry*origin,rows,lookup(features,qu),l,k)+carry*origin[qu]
        def inner(par):
            return np.mean([np.mean((direct(tr[groups[tr]!=c],tr[groups[tr]==c],par)-future[tr[groups[tr]==c]])**2)
                           for c in set(groups[tr])])
        chosen=min(configs,key=inner)
        pred={"open":origin[test]+coef@b.T,"direct":direct(tr,test,chosen),
              "full_open":origin[test]+base,"time_mean":ridge([schedule],future,tr,[schedule[test]]),
              "persist":origin[test]}
        for method in ["cone","ray","reverse","shrink","perm","zero","concat"]:
            out=[]
            for idx,u in zip(test,coef):
                mask=np.argsort(-np.mean(np.abs(vel[tr]),axis=0),kind="stable")[:24]
                j=b[mask];q=vel[idx,mask]
                if method=="concat":
                    blocks=features+[vel]
                    v=ridge(blocks,delta,tr,lookup(blocks,[idx]))[0]@b
                elif method=="ray": v=adjust(u,j,q,"ray")
                elif method=="reverse":v=adjust(u,j,-q,"cone")
                elif method=="perm":v=adjust(u,j,np.random.default_rng(109).permutation(q),"cone")
                elif method=="zero":v=u
                else:
                    v=adjust(u,j,q,"cone")
                    if method=="shrink":v=u*(np.linalg.norm(v)/(np.linalg.norm(u)+1e-15))
                out.append(origin[idx]+b@v)
                if method=="cone":
                    diag.append(dict(group=str(group),origin=int(s[idx]),target=int(t[idx]),days=float(stop[idx]-start[idx]),
                                     direction_cos=cosine(q,delta[idx,mask]),step_cos=cosine(j@u,q),
                                     adjusted_cos=cosine(j@v,q),step_change=float(np.linalg.norm(v-u))))
            pred[method]=np.array(out)
        fold_scores.append({k:float(np.sqrt(np.mean((v-future[test])**2))) for k,v in pred.items()})
        for k,v in pred.items():store.setdefault(k,[]).extend(v)
        saved_indexes.extend(test.tolist());labels.extend(future[test])
        np.savez_compressed(root/f"hl60-fold-{len(fold_scores)-1}.npz",basis=b,genes=ix,train_pairs=tr,
                            component=np.array(group),train_features=np.concatenate([f[tr] for f in features],axis=1),
                            train_targets=delta[tr],train_direction=vel[tr],held=test,selected=np.array(chosen,dtype=str))
    scores={k:float(np.mean([row[k] for row in fold_scores])) for k in store}
    np.savez_compressed(root/"hl60-pred.npz",**store,truth=np.array(labels),components=groups[saved_indexes],pairs=pairs[saved_indexes])
    (root/"hl60.json").write_text(json.dumps(dict(data=metadata,scores=scores,per_component=fold_scores,
                    order=sorted(set(groups)),directions=diag),indent=2,allow_nan=False))


if __name__=="__main__":main(Path(sys.argv[1]))
