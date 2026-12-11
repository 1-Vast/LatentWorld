"""Fit a train-only rooted diffusion coordinate and a root-free matching control."""
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh
from scipy.spatial import cKDTree

from joint_encoder import balance

REF_PER_BAG=20
GRAPH_DIM=12
DIFFUSION_DIM=8


def bags_from_edges(path,geometry,p):
    with np.load(geometry,allow_pickle=False) as f:
        indices=f["encoder_cols"]
    bags,metadata={},{}
    with np.load(path,allow_pickle=False) as f:
        for phase,ids,times in (("source",p.source_id,p.time),
                                ("target",p.target_id,p.time+p.hours)):
            data=f[phase+"_x"][:,:,indices]
            valid=f[phase+"_valid"]
            for row,key in enumerate(ids):
                x=data[row,valid[row]]
                info=(p.study[row],p.pool[row],p.donor[row],p.split[row],times[row])
                if key in bags:
                    np.testing.assert_array_equal(bags[key],x)
                    assert metadata[key]==info
                else:
                    bags[key]=x.copy()
                    metadata[key]=info
    return bags,metadata


def fit_reference(points,clock):
    # Identification uses a public experiment's earliest training phase only for the root.
    mean=points.mean(0)
    scale=np.maximum(points.std(0),.15)
    x=(points-mean)/scale
    axes=np.linalg.svd(x,full_matrices=False)[2][:GRAPH_DIM].T
    y=x@axes
    tree=cKDTree(y)
    distance,indices=tree.query(y,k=97)
    for k in (24,48,96):
        rad=np.maximum(distance[:,k],1e-8)
        dist=distance[:,1:k+1]
        nbr=indices[:,1:k+1]
        val=np.exp(-dist**2/(rad[:,None]*rad[nbr]))
        rows=np.repeat(np.arange(len(y)),k)
        W=coo_matrix((val.ravel(),(rows,nbr.ravel())),shape=(len(y),len(y))).tocsr()
        W=W.maximum(W.T)
        if connected_components(W,directed=False,return_labels=False)==1:
            break
    else:
        raise ValueError("The candidate teacher has no single early-rooted support.")
    degree=np.asarray(W.sum(axis=1)).ravel()
    norm=diags(1/np.sqrt(degree))
    values,U=eigsh(norm@W@norm,k=DIFFUSION_DIM+1,which="LA",tol=1e-9,
                   v0=np.random.default_rng(208).normal(size=len(y)))
    order=np.argsort(values)[::-1][1:]
    values=np.clip(values[order],1e-10,1-1e-8)
    coords=(U[:,order]/np.sqrt(degree[:,None]))*(values/(1-values))
    chosen=clock==clock.min()
    early=np.flatnonzero(chosen)
    nearest=np.argsort(np.sum((y[early]-y[early].mean(0))**2,axis=1),kind="stable")[:16]
    root=coords[early[nearest]].mean(0)
    centroid=coords.mean(0)
    r=np.linalg.norm(coords-root,axis=1)
    g=np.linalg.norm(coords-centroid,axis=1)
    support=float(np.quantile(distance[:,12],.95))
    return dict(mean=mean,scale=scale,axes=axes,train_projection=y,
                root_dist=r,geometry_dist=g,root=root,centroid=centroid,
                root_size=len(nearest),eigen=values,train_neighborhood_q95=support,
                graph_neighbors=k,earliest_hours=float(clock.min()))


def project(bags,ref):
    # Trained graph and range remain frozen. The held cell only queries reference neighbors.
    tree=cKDTree(ref["train_projection"])
    projected=((bags-ref["mean"])/ref["scale"])@ref["axes"]
    d,n=tree.query(projected,k=12)
    w=np.exp(-(d/(d[:,-1:]+1e-12))**2)
    w/=w.sum(1,keepdims=True)
    summaries=[]
    for name in ("root_dist","geometry_dist"):
        c=ref[name]
        pred=np.sum(c[n]*w,axis=1)
        rank=(np.searchsorted(np.sort(c),pred,side="right")+.5)/(len(c)+1)
        summaries.append(np.column_stack((rank,rank**2,(rank>=.75).astype(float))).mean(0))
    return np.stack(summaries),float((d[:,-1]>ref["train_neighborhood_q95"]).mean())


def teachers(bags,metadata):
    weights,targets,diag={}, {}, {}
    for study in ("Cuomo","Jerber"):
        valid=[k for k,a in metadata.items() if a[0]==study]
        train=[k for k in valid if metadata[k][3]=="train"]
        points,times=[],[]
        rng=np.random.default_rng(20261211)
        for t in sorted({metadata[k][4] for k in train}):
            stage=[k for k in train if metadata[k][4]==t]
            pool=np.array([metadata[k][1] for k in stage])
            donor=np.array([metadata[k][2] for k in stage])
            mass=balance(pool,donor)
            num=np.maximum(2,np.round(mass*1100).astype(int))
            for key,m in zip(stage,num):
                x=bags[key]
                s=rng.choice(len(x),min(m,REF_PER_BAG,len(x)),replace=False)
                points.append(x[s])
                times.extend([t]*len(s))
        ref=fit_reference(np.concatenate(points),np.array(times))
        weights[study]=ref
        stage_summary={}
        for key in valid:
            summary,out=project(bags[key],ref)
            targets[key]=summary
            stage=f"{metadata[key][3]}_{metadata[key][4]}"
            stage_summary.setdefault(stage,[]).append(np.r_[summary[0],out])
        diag[study]=dict(ref_cells=len(times),ref_bags=len(train),neighbors=ref["graph_neighbors"],
                         eigenvalues=ref["eigen"].tolist(),earliest_hours=ref["earliest_hours"],
                         stages={k:dict(bags=len(v),mean_pseudotime=float(np.mean(v,axis=0)[0]),
                                        mean_ood=float(np.mean(v,axis=0)[-1])) for k,v in stage_summary.items()})
    return targets,diag,weights
