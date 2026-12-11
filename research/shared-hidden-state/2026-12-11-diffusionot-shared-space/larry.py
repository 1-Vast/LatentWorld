"""Action-conditioned distribution replay on public clone-split fate annotations."""
from dataclasses import dataclass
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import requests

import numpy as np
import pandas as pd
from scipy.io import mmread
from scipy.optimize import least_squares
from scipy.special import ndtri
from sklearn.linear_model import LogisticRegression

from jerber import advance


HERE = Path(__file__).resolve().parent
SOURCE_DIR = HERE.parents[1]/"world-model-core/2026-12-02-three-tests"
ARMS = ("G-csf","M-csf")
DAYS = (2,4,6)
TYPES = ("Undifferentiated","Mo","Neu","Er","Other")
Q = np.array([.1,.25,.5,.75,.9])
V = np.array([[1.,0.],[0.,1.],[.7071067811865475,.7071067811865475],
              [.7071067811865475,-.7071067811865475]])
STANDARD = ndtri((np.arange(9)+.5)/9)
QUADRATURE = np.array(np.meshgrid(STANDARD,STANDARD)).reshape(2,-1).T


@dataclass
class Raw:
    coords: np.ndarray
    names: np.ndarray
    codes: np.ndarray
    groups: dict
    stages: dict
    digests: dict


def load():
    receipt = json.loads((SOURCE_DIR/"larry-source.json").read_text())
    def grab(name):
        entry = receipt[name]
        for attempt in range(3):
            try:
                with requests.get(entry["url"],timeout=(15,30)) as response:
                    response.raise_for_status()
                    data=response.content
                digest = sha256(data).hexdigest()
                if len(data)!=entry["bytes"] or digest!=entry["sha256"]:
                    raise ValueError(f"Invalid public file: {name}")
                return data,digest
            except (requests.RequestException,ValueError):
                if attempt==2:
                    raise
    meta,hmeta = grab("metadata.txt.gz")
    matrix,hmat = grab("clone_matrix.mtx.gz")
    frame = pd.read_csv(BytesIO(meta),sep="\t",compression="gzip")
    mat = mmread(BytesIO(gzip.decompress(matrix))).tocsc()
    assert len(frame)==mat.shape[1]
    unique = np.diff(mat.indptr)==1
    code = np.full(len(frame),-1,dtype=int)
    code[unique] = mat.indices[mat.indptr[:-1][unique]]
    x = frame[["SPRING-x","SPRING-y"]].to_numpy()
    assert np.isfinite(x).all()
    calls = frame["Cell type annotation"].to_numpy()
    names = np.array([TYPES.index(v) if v in TYPES else len(TYPES)-1 for v in calls])
    stages = {}
    day = frame["Time point"].to_numpy()
    arm = frame["Cytokine condition"].to_numpy()
    stages[0] = np.flatnonzero(unique & (day==2))
    for arm_id,label in enumerate(ARMS):
        for j,t in enumerate(DAYS[1:]):
            stages[1+2*arm_id+j]=np.flatnonzero(unique & (arm==label) & (day==t))
    groups={}
    for stage,rows in stages.items():
        order=np.argsort(code[rows],kind="stable")
        ordered=rows[order]
        values,ptr=np.unique(code[ordered],return_index=True)
        for c,ids in zip(values,np.split(ordered,ptr[1:])):
            groups[int(c),stage]=ids
    return Raw(x,names,code,groups,stages,{"metadata":hmeta,"barcodes":hmat})


def projected(s):
    m,c=s
    p=m@V.T
    std=np.sqrt(np.maximum(np.einsum("pd,...dk,pk->...p",V,c,V),1e-10))
    return p,std


def q_normal(s):
    m,std=projected(s)
    return m[...,None]+std[...,None]*ndtri(Q)


def q_emp(x):
    return np.quantile(x@V.T,Q,axis=0).T


def emp_fate(raw,ids):
    return np.bincount(raw.names[ids],minlength=len(TYPES))/len(ids)


def moment(x,prior=None):
    m=x.mean(0)
    c=(x-m).T@(x-m)
    if prior is not None:
        return m,(c+2*prior)/(len(x)+2)
    return m,c/len(x)


def pack(s):
    m,c=s
    scale=np.sqrt(np.maximum(c.diagonal(axis1=-1,axis2=-2),1e-6))
    r=np.clip(c[...,0,1]/(scale[...,0]*scale[...,1]),-.98,.98)
    return np.concatenate((m,np.log(scale),np.arctanh(r)[...,None]),axis=-1)


def unpack(y):
    m=y[...,:2]
    s=np.exp(y[...,2:4])
    rho=np.tanh(y[...,4])
    c=s[...,:,None]*s[...,None,:]
    c[...,0,1]*=rho
    c[...,1,0]*=rho
    return m,c


def predict_ridge(x,y,z,penalty=4.):
    m=x.mean(0)
    scale=np.maximum(x.std(0),.1)
    x=(x-m)/scale
    w=np.linalg.solve(x.T@x+penalty*np.eye(x.shape[1]),x.T@(y-y.mean(0)))
    return (z-m)/scale@w+y.mean(0)


def fate_model(x,labels):
    # Fixed common map, fitted only on terminal cells allowed by the outer split.
    def features(v):
        return np.column_stack((v,v**2,v[:,0]*v[:,1]))
    f=LogisticRegression(max_iter=150).fit(features(x),labels)
    def read(state):
        m,c=state
        val,vec=np.linalg.eigh(c)
        z=m+QUADRATURE@(vec*np.sqrt(np.maximum(val,1e-10))).T
        pp=np.zeros(len(TYPES))
        pp[f.classes_]=f.predict_proba(features(z)).mean(0)
        return pp
    return read


def transport(rows,diffusive):
    # Separate action velocities in common coordinates and the same diffusion coefficient.
    states, targets, actions, intervals, weights = zip(*rows)
    x = tuple(np.stack(v) for v in zip(*states))
    expected = projected(tuple(np.stack(v) for v in zip(*targets)))
    actions,dt,w = np.array(actions),np.array(intervals),np.sqrt(weights)[:,None]
    def decode(v):
        return v[:4].reshape(2,2),v[4:8].reshape(2,2),v[8] if diffusive else 0.
    def objective(v):
        a,b,d=decode(v)
        # advance supports per-row affine parameters.
        y=projected(advance(x,dt,a[actions],b[actions],d))
        return np.concatenate([((p-q)*w).ravel() for p,q in zip(y,expected)]+[.03*v])
    bounds=(np.r_[np.full(4,-2.),np.full(4,-5.),[0.] if diffusive else []],
            np.r_[np.full(4,1.),np.full(4,5.),[2.] if diffusive else []])
    fit=least_squares(objective,np.r_[np.zeros(8),[.05] if diffusive else []],bounds=bounds,max_nfev=150)
    if not fit.success:
        raise RuntimeError(fit.message)
    return decode(fit.x)


def fit_rows(x,raw,allowed,mom,prior):
    # Use identical snapshot support for pooled and clone-linked versions per observed edge.
    pool=[]; paired=[]
    for arm in range(2):
        stages=(0,1+arm*2,2+arm*2)
        for a,b,t in ((0,1,1),(1,2,1)):
            s0,s1=stages[a],stages[b]
            common=[c for c in allowed if (c,s0) in mom and (c,s1) in mom]
            for c in common:
                paired.append((mom[c,s0],mom[c,s1],arm,t,1/len(common)))
            source=np.concatenate([raw.groups[c,s0] for c in common])
            future=np.concatenate([raw.groups[c,s1] for c in common])
            pool.append((moment(x[source],prior),moment(x[future],prior),arm,t,1.))
    return pool,paired


def advance_arm(state,param,arm,dt=1.):
    a,b,d=param
    return advance(state,dt,a[arm],b[arm],d)


def predict(param,start,arm):
    mid=advance_arm(start,param,arm)
    end=advance_arm(mid,param,arm)
    # Check the same saved state can be reloaded and its mathematical flow composes.
    saved=tuple(v.copy() for v in mid)
    for lhs,rhs in zip(advance_arm(start,param,arm,2.),advance_arm(saved,param,arm)):
        np.testing.assert_allclose(lhs,rhs,atol=1e-9)
    return saved,end


def encode(raw, allowed_mask, train_d2, method):
    if method=="published":
        x=raw.coords
    elif method in ("pca_d2","pca_all"):
        candidates=np.concatenate(list(raw.stages.values()))
        fit_ids = train_d2 if method=="pca_d2" else candidates[allowed_mask[candidates]]
        assert allowed_mask[fit_ids].all()
        fit=raw.coords[fit_ids].astype(float)
        location=fit.mean(0)
        scale=np.maximum(fit.std(0),.15)
        whitened=(fit-location)/scale
        eigenvalues,axes=np.linalg.eigh(whitened.T@whitened)
        assert (eigenvalues[-2:]>0).all()
        x=((raw.coords-location)/scale)@axes[:,-2:]
    else:
        raise ValueError(method)
    return (x-x[train_d2].mean(0))/x[train_d2].std(0)


def folds(raw, only_fold=None, encoding="published"):
    complete=sorted(c for c,s in raw.groups if s==0 and (c,2) in raw.groups and (c,4) in raw.groups)
    held_groups=np.array_split(sorted(complete,key=lambda c:sha256(f"larry-v1-{c}".encode()).digest()),5)
    all_clones=sorted({c for c,_ in raw.groups})
    prediction_rows=[]
    for fold,test in enumerate(held_groups):
        if only_fold is not None and fold!=only_fold:
            continue
        forbidden=set(test.tolist())
        allowed=[c for c in all_clones if c not in forbidden]
        use=(raw.codes>=0)&~np.isin(raw.codes,test)
        train_d2=raw.stages[0][use[raw.stages[0]]]
        x=encode(raw,use,train_d2,encoding)
        prior=moment(x[train_d2])[1]
        mom={k:moment(x[v],prior) for k,v in raw.groups.items()}
        pooled,linked=fit_rows(x,raw,allowed,mom,prior)
        weights={}
        for subset,pairs in (("pooled",pooled),("linked",linked)):
            for diffusion in (False,True):
                weights[subset+("_diffusion" if diffusion else "_deterministic")]=transport(pairs,diffusion)
        end_train=np.concatenate([raw.stages[j][use[raw.stages[j]]] for j in (2,4)])
        assert not np.isin(raw.codes[np.r_[train_d2,end_train]],test).any()
        reader=fate_model(x[end_train],raw.names[end_train])
        direct={}
        for arm in range(2):
            s4,s6=1+arm*2,2+arm*2
            eligible=[c for c in allowed if (c,0) in mom and (c,s6) in mom]
            x0=np.stack([pack(mom[c,0]) for c in eligible])
            yy=np.stack([emp_fate(raw,raw.groups[c,s6]) for c in eligible])
            gyy=np.stack([pack(mom[c,s6]) for c in eligible])
            qq=np.stack([q_emp(x[raw.groups[c,s6]]) for c in eligible])
            eligible4=[c for c in allowed if all((c,s) in mom for s in (0,s4,s6))]
            x4=np.stack([np.r_[pack(mom[c,0]),pack(mom[c,s4])] for c in eligible4])
            yy4=np.stack([emp_fate(raw,raw.groups[c,s6]) for c in eligible4])
            qy4=np.stack([q_emp(x[raw.groups[c,s6]]) for c in eligible4])
            eligible_split=[c for c in eligible4 if len(raw.groups[c,s4])>=2]
            split_x=[np.stack([np.r_[pack(mom[c,0]),pack(moment(x[raw.groups[c,s4][h::2]],prior))]
                               for c in eligible_split]) for h in (0,1)]
            split_y=np.stack([emp_fate(raw,raw.groups[c,s6]) for c in eligible_split])
            split_q=np.stack([q_emp(x[raw.groups[c,s6]]) for c in eligible_split])
            direct[arm]=x0,yy,gyy,qq,x4,yy4,qy4,split_x,split_y,split_q
        for ci,c in enumerate(test):
            source=mom[c,0]
            swapped=mom[test[(ci+1)%len(test)],0]
            for arm in range(2):
                s4,s6=1+arm*2,2+arm*2
                y=emp_fate(raw,raw.groups[c,s6])
                qy=q_emp(x[raw.groups[c,s6]])
                q4=q_emp(x[raw.groups[c,s4]]) if (c,s4) in mom else None
                def add(name,e,q,mid=None,reference=q4):
                    prediction_rows.append((int(c),arm,fold,name,y,e,qy,q,reference,mid))
                for name,param in weights.items():
                    mid,end=predict(param,source,arm)
                    add(name,reader(end),q_normal(end),q_normal(mid))
                    other,_=predict(param,swapped,arm)
                    altered=(source[0]+other[0]-swapped[0],mid[1])
                    future=advance_arm(altered,param,arm)
                    add(name+"_swap",reader(future),q_normal(future),q_normal(altered))
                    if q4 is not None:
                        live=mom[c,s4]
                        future=advance_arm(live,param,arm)
                        add(name+"_observed",reader(future),q_normal(future),q4)
                x0,labels,gaussian,qx,x4,labels4,qx4,split_x,split_y,split_q=direct[arm]
                def simplex(z):
                    z=np.maximum(z,0.)
                    return z/z.sum()
                endpoint=predict_ridge(x0,qx.reshape(len(x0),-1),pack(source)).reshape(qy.shape)
                add("direct",simplex(predict_ridge(x0,labels,pack(source))),endpoint)
                state=unpack(predict_ridge(x0,gaussian,pack(source)))
                add("direct_gaussian",reader(state),q_normal(state))
                add("common",labels.mean(0),qx.mean(0))
                if q4 is not None:
                    query=np.r_[pack(source),pack(mom[c,s4])]
                    out=predict_ridge(x4,qx4.reshape(len(x4),-1),query).reshape(qy.shape)
                    add("direct_observed",simplex(predict_ridge(x4,labels4,query)),out,q4)
                if all(len(raw.groups.get((c,s),()))>=2 for s in (1,3)):
                    for half in (0,1):
                        visible=x[raw.groups[c,s4][half::2]]
                        separate=q_emp(x[raw.groups[c,s4][1-half::2]])
                        observed=moment(visible,prior)
                        tag=f"_split{half}"
                        for name in ("linked_diffusion","linked_deterministic"):
                            param=weights[name]
                            mid,end=predict(param,source,arm)
                            add(name+tag,reader(end),q_normal(end),q_normal(mid),separate)
                            future=advance_arm(observed,param,arm)
                            add(name+"_observed"+tag,reader(future),q_normal(future),q_emp(visible),separate)
                        query=np.r_[pack(source),pack(observed)]
                        fx=split_x[half]
                        out=predict_ridge(fx,split_q.reshape(len(fx),-1),query).reshape(qy.shape)
                        add("direct_observed"+tag,simplex(predict_ridge(fx,split_y,query)),out,q_emp(visible),separate)
    return prediction_rows


def summarize(rows):
    score={}
    measured_arms={}
    truth={}
    for c,a,_,name,y,_,_,_,_,_ in rows:
        if name=="direct_observed":
            measured_arms.setdefault(c,set()).add(a)
        if name=="common":
            truth[c,a]=y
    common4={c for c,arms in measured_arms.items() if arms=={0,1}}
    zero={}
    for subset in ("all","two_midpoints"):
        chosen=sorted({c for c,_ in truth} if subset=="all" else common4)
        response=np.stack([truth[c,1]-truth[c,0] for c in chosen])
        zero[subset]=dict(clones=len(chosen),branch=float(np.sqrt(np.mean(response**2))),
                          centered=float(np.sqrt(np.mean((response-response.mean(0))**2))))
        report={}
        for method in sorted({r[3] for r in rows}):
            if "_split" in method:
                continue
            units={}
            for c,arm,fold,name,y,p,q,t,q4,m in rows:
                if name==method and (subset=="all" or c in common4):
                    units.setdefault(c,{})[arm]=(p-y,t-q, t-m-(q-q4) if m is not None and q4 is not None else None)
            paired=[tuple(v[a] for a in (0,1)) for v in units.values() if len(v)==2]
            if not paired or (subset=="all" and method.endswith("_observed")):
                continue
            fate,quant=(np.stack([[v[0][i],v[1][i]] for v in paired]) for i in (0,1))
            changes=[change for v in paired for _,_,change in v if change is not None]
            diff=fate[:,1]-fate[:,0]
            report[method]=dict(clones=len(paired),fate_branch_rmse=float(np.sqrt(np.mean(diff**2))),
                fate_centered_branch_rmse=float(np.sqrt(np.mean((diff-diff.mean(0))**2))),
                quantile_endpoint_rmse=float(np.sqrt(np.mean(quant**2))),
                quantile_branch_rmse=float(np.sqrt(np.mean((quant[:,1]-quant[:,0])**2))),
                post_cut_change_rmse=float(np.sqrt(np.mean(np.array(changes)**2))) if changes else None)
        score[subset]=report
    split_scores={}
    for method in sorted({r[3][:-7] for r in rows if r[3].endswith("_split0")}):
        by_half=[]
        for half in (0,1):
            items=[r for r in rows if r[3]==method+f"_split{half}"]
            assert len(items)==10
            units={}
            for c,a,_,_,y,p,q,t,reference,mid in items:
                units.setdefault(c,{})[a]=(p-y,t-mid-(q-reference))
            fate=np.stack([v[1][0]-v[0][0] for v in units.values()])
            change=np.stack([v[a][1] for v in units.values() for a in (0,1)])
            by_half.append([np.mean(fate**2),np.mean(change**2)])
        f,c=np.sqrt(np.mean(by_half,axis=0))
        split_scores[method]=dict(clones=5,fate_branch_rmse=float(f),post_cut_change_rmse=float(c))
    score["disjoint_midpoint_cells"]=split_scores
    return score,zero


def support(data):
    n=lambda c,s: len(data.groups.get((c,s),()))
    eligible=sorted(c for c,s in data.groups if s==0 and n(c,2)>0 and n(c,4)>0)
    both=[c for c in eligible if min(n(c,1),n(c,3))>0]
    return dict(endpoint_clones=len(eligible),two_midpoint_clones=len(both),
                disjoint_midpoint_halves_clones=sum(min(n(c,1),n(c,3))>=2 for c in both),
                endpoint_cells_per_clone_arm_median=float(np.median([n(c,s) for c in eligible for s in (2,4)])))


def audit_outcome_isolation(data,rows,encoding="published"):
    held_rows=[r for r in rows if r[2]==0]
    held=sorted({r[0] for r in held_rows})
    future=np.concatenate([v for (c,s),v in data.groups.items() if c in held and s in (2,4)])
    altered=Raw(data.coords.copy(),data.names.copy(),data.codes,data.groups,data.stages,data.digests)
    altered.coords[future]+=654.321
    altered.names[future]=(altered.names[future]+1)%len(TYPES)
    replay=folds(altered,only_fold=0,encoding=encoding)
    assert len(held_rows)==len(replay)
    for original,changed in zip(held_rows,replay):
        assert original[:4]==changed[:4]
        np.testing.assert_array_equal(original[5],changed[5])
        np.testing.assert_array_equal(original[7],changed[7])
    return dict(clones=len(held),altered_endpoint_cells=len(future),forecast_arrays=len(replay)*2)


if __name__=="__main__":
    data=load()
    rows=folds(data)
    scores,zero=summarize(rows)
    result=dict(source_hashes=data.digests,score=scores,zero=zero,support=support(data),
                outcome_isolation=audit_outcome_isolation(data,rows),
                scope="Published pooled SPRING embedding; clone held out of all transition and fate fitting; not independent cultivation.")
    (HERE/"larry_scores.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
