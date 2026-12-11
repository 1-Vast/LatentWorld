"""Add future pseudotime summaries to an otherwise shared real-time RNA flow."""
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import eigh

from joint_encoder import (DIM, STEPS, RIDGE, adam, assess, attenuation, balance,
                           fit_direct, load_panel, objective, retract, sha256,
                           summarize, swap_index, tangent, training_examples)
from teacher import bags_from_edges, teachers

BUDGETS={"full":None,"scarce_208":208,"scarce_541":541}
AUX_WEIGHT=.25


def training_mask(p,seed):
    train=p.split=="train"
    if seed is None:
        return train
    choice=set()
    rng=np.random.default_rng(seed)
    for pool in np.unique(p.pool[train]):
        donors=np.unique(p.donor[train&(p.pool==pool)])
        take=max(1,int(np.ceil(len(donors)/3)))
        choice.update(rng.choice(donors,take,replace=False))
    mask=train&np.isin(p.donor,list(choice))
    np.testing.assert_array_equal(mask[p.first],mask[p.second])
    return mask


def realign(p,bags,metadata,keep):
    # All dynamic-model stage references and RNA scalers are recomputed in the admitted budget.
    selection=set(p.source_id[keep])|set(p.target_id[keep])
    observed={k:v.mean(0,dtype=float) for k,v in bags.items()}
    actual={}
    for a,b,c,d in zip(p.source_id,p.target_id,p.ys+p.source_ref,p.yt+p.target_ref):
        actual[a]=c
        actual[b]=d
    obs={k:np.r_[v,actual[k]] for k,v in observed.items()}
    stage={}
    for key in sorted(selection):
        who,pool,donor,_,time=metadata[key]
        stage.setdefault((who,time),[]).append(key)
    ref={}
    for k,values in stage.items():
        w=balance(np.array([metadata[q][1] for q in values]),np.array([metadata[q][2] for q in values]))
        ref[k]=w@np.stack([obs[q] for q in values])
    def ref_matrix(ids):
        return np.array([ref[(metadata[k][0],metadata[k][4])] for k in ids])

    n=p.xs.shape[1]
    src_ref,tgt_ref=ref_matrix(p.source_id),ref_matrix(p.target_id)
    s=np.stack([obs[k] for k in p.source_id])-src_ref
    t=np.stack([obs[k] for k in p.target_id])-tgt_ref
    w=balance(p.pool[keep],p.donor[keep])
    scale=np.maximum(np.sqrt(w@(s[keep,:n]**2)),.05)
    C=p.cov*np.outer(p.scale,p.scale)/np.outer(scale,scale)
    C=(C+C.T)/(2*np.trace(C))
    split=np.where((p.split=="train")&~keep,"static",p.split)
    return replace(p,split=split,xs=s[:,:n]/scale,xt=t[:,:n]/scale,ys=s[:,n:],yt=t[:,n:],
                   source_ref=src_ref[:,n:],target_ref=tgt_ref[:,n:],scale=scale,cov=C)


def auxiliary_labels(p,targets):
    allowed=p.split=="train"
    e=np.flatnonzero(allowed)
    j=p.second[allowed[p.first]]
    ids=p.target_id[np.r_[e,j]]
    labels=np.stack([targets[key] for key in ids])
    raw,geometry=labels[:,0],labels[:,1]
    group=np.c_[p.study[np.r_[e,j]],p.time[np.r_[e,j]]+p.hours[np.r_[e,j]]]
    mu=np.empty_like(raw)
    for x in np.unique(group,axis=0):
        rows=(group==x).all(axis=1)
        # Avoid duplicate targets contributing extra mass to the template.
        _,distinct=np.unique(ids[rows],return_index=True)
        mu[rows]=raw[rows][distinct].mean(axis=0)
    return dict(none=raw,progress=raw,template=mu,geometry=geometry,residual=raw-mu)


def task(q,rate,data,C,target,amount):
    base=objective(q,rate,data,C,1.,"flow")
    x,y,a,b,w=data
    future=a>0
    tx=x[future]
    tw=w[future]/w[future].sum()
    f,df=attenuation(a[future],b[future],rate,"flow")
    z=tx@q
    u=z*f
    m=tw@u
    f0=u-m
    goal=tw@target
    scale=np.maximum(np.sqrt(tw@((target-goal)**2)),.02)
    v=(target-goal)/scale
    X=f0.T*tw
    head=np.linalg.solve(X@f0+RIDGE*np.eye(DIM),X@v)
    r=f0@head-v
    aux=(tw@np.sum(r*r,axis=1)+RIDGE*np.sum(head**2))/target.shape[1]
    derivative=2*tw[:,None]*(r@head.T)/target.shape[1]
    dq=tx.T@(derivative*f)
    dr=np.sum(derivative*z*df,axis=0)
    base["loss"]+=amount*aux
    base["q"]+=amount*dq
    base["rate"]+=amount*dr
    base.update(auxiliary=float(aux),aux_q=float(np.linalg.norm(tangent(q,dq,0))),
                head=head,head_location=m,head_scale=scale,head_target_mean=goal)
    return base


def fit(q0,data,C,y,amount):
    q=q0.copy()
    r=np.full(DIM,np.log(.04))
    qm,qv=np.zeros_like(q),np.zeros_like(q)
    rm,rv=np.zeros_like(r),np.zeros_like(r)
    trace=[]
    for step in range(1,STEPS+1):
        state=task(q,r,data,C,y,amount)
        if step in (1,40,80,120):
            trace.append(dict(step=step,auxiliary=state["auxiliary"],aux_q=state["aux_q"],
                              core_gradient=float(np.linalg.norm(tangent(q,state["future_q"],0)))))
        dq=tangent(q,state["q"],0)
        move=adam(dq,qm,qv,step)
        q=retract(q,-.0025*tangent(q,move,0),0)
        r=np.clip(r-.025*adam(state["rate"],rm,rv,step),-10,2)
    final=task(q,r,data,C,y,amount)
    np.testing.assert_allclose(q.T@q,np.eye(DIM),atol=1e-12)
    return q,r,final,trace


def gradient_check(q,data,C,y):
    rng=np.random.default_rng(203)
    dr=rng.normal(size=DIM)
    dr/=np.linalg.norm(dr)
    dq=tangent(q,rng.normal(size=q.shape),0)
    dq/=np.linalg.norm(dq)
    r=np.full(DIM,np.log(.04))
    s=task(q,r,data,C,y,AUX_WEIGHT)
    eps=1e-5
    plus=task(retract(q,eps*dq,0),r+eps*dr,data,C,y,AUX_WEIGHT)["loss"]
    minus=task(retract(q,-eps*dq,0),r-eps*dr,data,C,y,AUX_WEIGHT)["loss"]
    measured=(plus-minus)/(2*eps)
    exact=np.sum(s["q"]*dq)+s["rate"]@dr
    np.testing.assert_allclose(measured,exact,atol=2e-7,rtol=2e-4)
    return dict(measured=float(measured),exact=float(exact))


def record(p,q,r,head,arrays,label):
    i,j=p.first,p.second
    a,b=p.hours[i]/24,p.hours[j]/24
    predict=lambda x,u,v: ((x@q)*attenuation(u,v,r,"flow")[0])@head
    forecasts,loss=assess(p,predict,swap_index(p))
    source=p.xs[i]@q
    middle=source*np.exp(-np.exp(r)*a[:,None])
    final=middle*np.exp(-np.exp(r)*b[:,None])
    np.testing.assert_allclose(final@head,forecasts["open"],atol=1e-12,rtol=0)
    # Keep each recipient's own origin and exchange only the predicted intermediate increment.
    own,peer,w=swap_index(p)
    exchanged=(source[own]+(middle-source)[peer])*np.exp(-np.exp(r)*b[own,None])
    wrong=np.mean((exchanged@head-p.yt[j[own]])**2,axis=1)
    eligible=np.bincount(own,minlength=len(i))>0
    loss["own_increment"]=np.where(eligible,loss["open"],np.nan)
    loss["swap_increment"]=np.where(eligible,np.bincount(own,w*wrong,minlength=len(i)),np.nan)
    arrays.update({label+"_q":q,label+"_rates":r,label+"_reader":head,label+"_origin":source,label+"_middle":middle,
                   **{label+"_"+key:v for key,v in forecasts.items()},
                   **{label+"_mse_"+key:v for key,v in loss.items()}})
    return summarize(p,loss)


def encode(x):
    if isinstance(x,(np.generic,np.ndarray)):
        return x.tolist()
    raise TypeError(type(x))


def run(edges,geom,out):
    out.mkdir(exist_ok=True,parents=True)
    base=load_panel(edges,geom)
    bags,info=bags_from_edges(edges,geom,base)
    targets,teacher_info,models=teachers(bags,info)
    for study,model in models.items():
        np.savez_compressed(out/("teacher_"+study+".npz"),**model)
    result={"teacher":teacher_info,"input_sha256":{"edges":sha256(edges),"geometry":sha256(geom)},"budgets":{}}
    for label,seed in BUDGETS.items():
        keep=training_mask(base,seed)
        p=realign(base,bags,info,keep)
        data=training_examples(p)
        x,y,a,b,w=data
        aux=auxiliary_labels(p,targets)
        assert all(len(z)==(a>0).sum() for z in aux.values())
        i,j=p.first,p.second
        q0=eigh(p.cov)[1][:,-DIM:][:,::-1]
        arrays=dict(pool=p.pool[i],donor=p.donor[i],study=p.study[i],split=p.split[i],time=p.time[i],
                    first_hours=p.hours[i],second_hours=p.hours[j],truth=p.yt[j],real_cut=p.ys[j])
        counts={role:dict(windows=int(np.sum(p.split[i]==role)),donors=len(np.unique(p.donor[i][p.split[i]==role])),
                          pools=len(np.unique(p.pool[i][p.split[i]==role]))) for role in ("train","val","test")}
        grants={name:len(np.unique(p.donor[keep&(p.study==name)])) for name in np.unique(p.study)}
        receipt=dict(scores={},fit={},counts=counts,gradient_check=gradient_check(q0,data,p.cov,aux["progress"]),
                     dynamic_donors=grants)
        for name,labels in aux.items():
            q,r,trained,trace=fit(q0,data,p.cov,labels,0. if name=="none" else AUX_WEIGHT)
            receipt["scores"][name]=record(p,q,r,trained["reader"],arrays,name)
            receipt["fit"][name]=dict(auxiliary=trained["auxiliary"],main=trained["temporal"],trace=trace)
            arrays.update({name+"_"+k:trained[k] for k in ("head","head_location","head_scale","head_target_mean")})
        swapped=swap_index(p)
        _,loss=assess(p,lambda a,b,c:np.zeros((len(a),y.shape[1])),swapped)
        receipt["scores"]["stage_mean"]=summarize(p,loss)
        val=p.split[i]=="val"
        days=(p.hours[i]+p.hours[j])/24
        direct,opt,dual=fit_direct(x,a+b,y,w,p.xs[i[val]],days[val],p.yt[j[val]],
                                  balance(p.pool[i[val]],p.donor[i[val]]))
        direct_pred,direct_loss=assess(p,lambda x,a,b:direct(x,a+b),swapped)
        receipt["scores"]["full_direct"]=summarize(p,direct_loss)
        receipt["fit"]["full_direct"]=opt
        arrays.update(direct_dual=dual,direct_train_x=x,direct_train_days=a+b,direct_open=direct_pred["open"])
        np.savez_compressed(out/(label+".npz"),**arrays)
        result["budgets"][label]=receipt
    (out/"scores.json").write_text(json.dumps(result,default=encode,indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__=="__main__":
    run(*(Path(x) for x in sys.argv[1:]))
