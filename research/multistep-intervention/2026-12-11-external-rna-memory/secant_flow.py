"""A shared stable ON flow from the observed W2-to-W3 common-action contrast."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import expm

from weekly_flow import fit_field, join_symbols, space_response


CAL=("acute","W1","C2","I2","C3","I3")
STATES=("W1","C2","I2","C3","I3","C4","I4")
GAP=148/168


def complete_basis(candidates):
    q=[]
    for a in candidates:
        v=a.copy()
        for u in q:
            v-=np.dot(v,u)*u
        norm=np.linalg.norm(v)
        if norm>1e-9:
            q.append(v/norm)
        if len(q)==3:
            return np.column_stack(q)
    raise ValueError("Training directions cannot identify rank three")


def make_bases(x):
    a,w,c,i,c3,i3=x
    early=space_response(x[:4]-w)
    first=[c-i,w-a]
    fallback=[(c+i)/2-w,c-w,i-w,*early.T]
    return {"early3":early,
            "wk3_mean3":complete_basis([*first,(c3+i3)/2-w,*fallback]),
            "secant3":complete_basis([*first,c3-i3,*fallback])}


def operators(d2,d3,r0):
    n2,n3=np.linalg.norm(d2),np.linalg.norm(d3)
    if n2<1e-9:
        raise ValueError("No measurable W2 training contrast in the calibrated subspace")
    u=d2/n2
    dot=d3@u
    orth=d3-dot*u
    side=np.linalg.norm(orth)
    if side>1e-9:
        v=orth/side
    else:
        v=np.eye(len(u))[np.argmin(np.abs(u))].copy()
        v-=u*(v@u);v/=np.linalg.norm(v)
    theta=float(np.arctan2(side,dot)) if n3>1e-9 else 0.
    rho=float(np.clip(n3/n2,.02,1.))
    parallel=float(np.clip(dot/n2,.02,1.))
    U=np.outer(u,u);P=U+np.outer(v,v);I=np.eye(len(u))
    J=np.outer(u,v)-np.outer(v,u)
    ring=np.log(rho)*P+np.log(r0)*(I-P)
    L={"ordinary":np.log(parallel)*U+np.log(r0)*(I-U),
       "same_norm_no_angle":ring,"rotate":ring+theta*J,"reverse":ring-theta*J}
    for G in L.values():
        assert np.linalg.eigvalsh((G+G.T)/2).max()<=1e-8
    if n3>1e-9 and side>1e-9:
        np.testing.assert_allclose(d2@expm(L["rotate"]),rho*n2*d3/n3,atol=1e-8)
    return L,dict(early_rho=r0,rho=rho,parallel_rho=parallel,theta=theta,norm2=n2,norm3=n3,
                  norm_ratio=n3/n2,plane=P,oriented_generator=J)


def moments(L,t):
    # For row-vector dynamics z'=zL+b, these blocks are exp(tL) and its time integral.
    n=len(L)
    block=np.zeros((2*n,2*n));block[:n,:n]=L;block[:n,n:]=np.eye(n)
    A=expm(t*block)
    return A[:n,:n],A[:n,n:]


def learned(L,edges):
    moments_by_time={t:moments(L,t) for _,_,t in edges}
    design=[];target=[]
    for x,y,t in edges:
        A,F=moments_by_time[t]
        design.append(F.T);target.append(y-x@A)
    b=np.linalg.lstsq(np.vstack(design),np.concatenate(target),rcond=None)[0]
    def push(z,t):
        if t not in moments_by_time:
            moments_by_time[t]=moments(L,t)
        A,F=moments_by_time[t]
        return z@A+b@F
    return b,push


def fold(sf,test,d,frozen,out,rows):
    condition,rep,expression,symbols=d
    get=lambda c,r: np.flatnonzero((condition==c)&(rep==r))
    others=sorted(set((1,2,3))-{test})
    train=np.array([[get(c,r).item() for r in others] for c in CAL])
    assert not np.any(np.isin(condition[train],["C4","I4"])) and not np.any(rep[train]==test)
    if frozen is None:
        names=np.array([str(s).strip() for s in symbols])
        counts=Counter(names)
        unique=np.array([bool(s) and counts[s]==1 for s in names])
        enough=np.expm1(expression[train[:4].ravel()]).mean(0)>=1.
        score=np.flatnonzero(unique & enough)
    else:
        score,_,_,_=join_symbols(symbols,frozen)
    if len(score)<3:
        raise ValueError("Fewer than three measurable RNA features")
    x=expression[np.ix_(train.ravel(),score)].reshape(len(CAL),2,-1).mean(1)
    query=expression[get("acute",test).item(),score]
    truth_ids={c:get(c,test) for c in STATES}
    # The branch matrices, affine coefficients, and bases below see x and query only.
    ytrue={c:expression[ix.item(),score] for c,ix in truth_ids.items() if len(ix)}
    archive=dict(score=score,genes=symbols[score],phase_labels=np.array(CAL),calibration_numbers=others,
                 train_rows=train,train_means=x,acute_query=query,test_number=test,acute_row=get("acute",test).item(),
                 observed_conditions=np.array(list(ytrue)),observed_rows=[truth_ids[c].item() for c in ytrue])
    d3by=expression[np.ix_(train[4],score)]-expression[np.ix_(train[5],score)]
    dot=float(d3by[0]@d3by[1])
    norm=np.linalg.norm(d3by[0])*np.linalg.norm(d3by[1])
    gate=dot>0
    archive.update(gate_on=gate,gate_cross_product=dot,gate_cosine=dot/norm if norm else np.nan,
                   gate_calibration_d3=d3by)
    for c,t in ytrue.items():
        archive["truth_"+c]=t
    def emit(name,cut,week2,week3,week4):
        predictions=dict(zip(STATES,[cut,*week2,*week3,*week4]))
        for c,v in predictions.items():
            archive[name+"_"+c]=v
        for n in (3,4):
            for arm in ("C","I"):
                label=arm+str(n)
                if label not in ytrue:
                    continue
                for metric,err in (("endpoint",predictions[label]-ytrue[label]),
                        ("change_from_W1",(predictions[label]-cut)-(ytrue[label]-ytrue["W1"])),
                        ("change_from_previous",(predictions[label]-predictions[arm+str(n-1)])-
                                                (ytrue[label]-ytrue[arm+str(n-1)]))):
                    rows.append((sf,test,n,arm,metric,name,float(np.mean(err**2))))
            c,i="C"+str(n),"I"+str(n)
            if c in ytrue and i in ytrue:
                e=(predictions[c]-predictions[i])-(ytrue[c]-ytrue[i])
                rows.append((sf,test,n,"pair","branch",name,float(e@e/len(e))))
    mu=x[1]
    for basis,D in make_bases(x).items():
        np.testing.assert_allclose(D.T@D,np.eye(3),atol=1e-8)
        z=(x-mu)@D; a,w,c,i,c3,i3=z
        early,rates,early_bias=fit_field(z[:4],[np.eye(3)])
        r0=float(rates.item())
        observed_z=(query-mu)@D
        common_cut=early(observed_z,1,GAP)
        if basis=="early3" and not gate:
            # The fallback's basis, rate and offsets see only calibration through week two.
            e2=[early(common_cut,j) for j in (1,0)]
            e3=[early(v,1) for v in e2];e4=[early(e3[0],1),early(e3[1],0)]
            er=lambda v:mu+np.asarray(v)@D.T
            for suffix in ("off_pooled","off_borrow"):
                key="gated_"+suffix
                archive[key+"_z"]=np.stack([common_cut,*e2,*e3,*e4])
                emit(key,er(common_cut),er(e2),er(e3),er(e4))
        laws,params=operators(c-i,c3-i3,r0)
        archive[basis+"_D"]=D;archive[basis+"_early_bias"]=early_bias;archive[basis+"_matched_W1_z"]=common_cut
        for key,val in params.items():
            archive[basis+"_"+key]=val
        for field,L in laws.items():
            on_bias,on=learned(L,[(a,w,GAP),(w,c,1.),(c,c3,1.),(i,i3,1.)])
            for off_kind,Loff in (("off_pooled",np.eye(3)*np.log(r0)),("off_borrow",L)):
                tag="_".join((basis,field,off_kind))
                off_bias,off=learned(Loff,[(w,i,1.)])
                archive[tag+"_L_on"]=L;archive[tag+"_L_off"]=Loff
                archive[tag+"_force_on"]=on_bias;archive[tag+"_force_off"]=off_bias
                for cut_name,cut in (("single_flow",on(observed_z,GAP)),("matched_W1",common_cut)):
                    key=tag+"_"+cut_name
                    z2=[on(cut,1.),off(cut,1.)]
                    z3=[on(v,1.) for v in z2]
                    z4=[on(z3[0],1.),off(z3[1],1.)]
                    np.testing.assert_allclose(z3[0]-z3[1],(z2[0]-z2[1])@expm(L),atol=5e-9)
                    for function,start,end in ((on,cut,z2[0]),(off,cut,z2[1]),(on,z2[1],z3[1]),(off,z3[1],z4[1])):
                        np.testing.assert_allclose(function(function(start,.5),.5),end,atol=5e-9)
                    archive[key+"_z"]=np.stack([cut,*z2,*z3,*z4])
                    read=lambda v:mu+np.asarray(v)@D.T
                    emit(key,read(cut),read(z2),read(z3),read(z4))
                    if gate and basis=="secant3" and field=="rotate" and cut_name=="single_flow":
                        label="gated_"+off_kind
                        archive[label+"_z"]=archive[key+"_z"]
                        emit(label,read(cut),read(z2),read(z3),read(z4))
    # Full RNA references use the same other-number W3 labels, without any W4 observations.
    q0,w,c,i,c3,i3=x
    pair3=[c3,i3];pair2=[c,i];m3=(c3+i3)/2
    on2=c-w;off2=i-w;on3=c3-c
    raw_early=space_response(x[:4]-w)
    _,r,_=fit_field((x[:4]-w)@raw_early,[np.eye(3)])
    for method,third,fourth in (
        ("W3_path_hold",pair3,pair3),
        ("W3_mean_add_week2",[m3,m3],[m3+on2,m3+off2]),
        ("W3_path_add_week2",pair3,[c3+on2,i3+off2]),
        ("W3_path_latest_moves",pair3,[c3+on3,i3+off2]),
        ("last_action",[m3,m3],[m3,i]),
        ("zero_branch_hold_W1",[w,w],[w,w])):
        emit("direct_"+method,w,pair2,third,fourth)
        # Give the direct map the held acute RNA as well; shared carry cancels in same-week contrasts.
        h=lambda k:float(r.item())**(k-20/168)*(query-q0)
        emit("direct_"+method+"_acute",w+h(1),[v+h(2) for v in pair2],
             [v+h(3) for v in third],[v+h(4) for v in fourth])
    # Score a forecast of zero directly on the measured change, with no endpoint interpolation.
    for n in (3,4):
        for arm in ("C","I"):
            label=arm+str(n)
            if label in ytrue:
                for metric,base in (("change_from_W1","W1"),("change_from_previous",arm+str(n-1))):
                    delta=ytrue[label]-ytrue[base]
                    rows.append((sf,test,n,arm,metric,"zero_change",float(np.mean(delta**2))))
    np.savez_compressed(out/f"source{sf}_rep{test}.npz",**archive)
    return dict(source_fold=sf,held_number=test,other_numbers=others,score_genes=len(score),
                d3_cross_product=dot,d3_cosine=float(dot/norm) if norm else None,gate_open=gate)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ("panel","out"):
        ap.add_argument("--"+k,type=Path,required=True)
    ap.add_argument("--source",type=Path,help="WM989 strict/seen folder for the prespecified target gene axes")
    ap.add_argument("--broad",action="store_true",help="Use unique nonempty symbols with calibration mean CPM >=1 through W2")
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with np.load(args.panel,allow_pickle=False) as src:
        data=tuple(src[k] for k in ("condition","rep","log_cpm","gene_symbol"))
    rows=[];digests=[];diagnostics=[]
    if args.broad:
        for test in (1,2,3):
            diagnostics.append(fold(0,test,data,None,args.out,rows))
    else:
        if args.source is None:
            ap.error("--source is required when --broad is absent")
        for sf in range(5):
            p=args.source/f"fold_{sf}.npz"
            digests.append(sha256(p.read_bytes()).hexdigest())
            with np.load(p,allow_pickle=False) as f:
                for test in (1,2,3):
                    diagnostics.append(fold(sf,test,data,f,args.out,rows))
    frame=pd.DataFrame(rows,columns=["source_fold","test_number","week","arm","metric","method","mse"])
    frame.to_csv(args.out/"unit_losses.csv",index=False)
    per=frame.groupby(["source_fold","week","metric","method","test_number"]).mse.mean()
    np.sqrt(per).rename("rmse").to_csv(args.out/"by_number.csv")
    scores=np.sqrt(per.groupby(["source_fold","week","metric","method"]).mean()).rename("rmse")
    scores.to_csv(args.out/"scores.csv")
    principal=scores.loc[(0,4)];paired=per.loc[(0,4,"branch")]
    assert set(paired.index.get_level_values("test_number"))=={1,2}
    key_methods=["secant3_ordinary_off_pooled_single_flow","secant3_same_norm_no_angle_off_pooled_single_flow",
                 "secant3_rotate_off_pooled_single_flow","secant3_reverse_off_pooled_single_flow",
                 "secant3_rotate_off_borrow_single_flow","early3_rotate_off_pooled_single_flow",
                 "wk3_mean3_rotate_off_pooled_single_flow","secant3_rotate_off_pooled_matched_W1",
                 "direct_W3_path_hold","direct_W3_mean_add_week2","direct_W3_path_add_week2",
                 "direct_W3_path_latest_moves","direct_last_action","direct_zero_branch_hold_W1","zero_change",
                 "gated_off_pooled","gated_off_borrow"]
    summary={"script_sha256":sha256(Path(__file__).read_bytes()).hexdigest(),"panel_sha256":sha256(args.panel.read_bytes()).hexdigest(),
        "wm_panel_sha256":digests,"primary_source_fold":0,"primary_test":"W4 both arms in numbers 1 and 2; I4 only in number 3.",
        "input":("Broad score axis: unique nonempty author gene symbols and mean CPM >=1 across the other two numbers' acute, W1, C2, I2 libraries. W3 and W4 cannot enter selection. Source fold 0 is a placeholder."
                 if args.broad else "WM989 supplies a fixed RNA gene list only. No WM drug, field or assay parameter is transferred."),
        "gate":"If the two calibration numbers' C3-I3 vectors have positive dot product on this score axis, use the secant3 rotation from d2 toward d3 (single_flow). Otherwise use the early3 isotropic field fit only through W2. The boundary is fixed at zero.",
        "training_diagnostics":diagnostics,
        "calibration":"All models use only the other two numbers' acute 20 h and weeks 1, 2, 3. Week 3 here tests an unseen number on actions/times already observed in calibration. Week 4 outcomes are never calibration inputs.",
        "clock":"One time unit is seven days. Acute-to-W1 interval is 148/168. A within-number difference across sampling times assumes archival labels correspond; no tracked culture or single-cell path is known.",
        "mechanism":"W3 gives ON for both branches. The signed planar generator is constrained by the W2/W3 same-action secant. Reverse and zero-angle controls match planar attenuation. OFF has one mean transition only: pooled scalar or borrowed ON operator are separate hypotheses.",
        "baselines":"Direct RNA templates can use both training W3 arms; last-action pools both W3 ON arms. Zero change is scored directly on measured deltas.",
        "fold0_W4":{},"fold0_individual_branch_RMSE":{}}
    for name in key_methods:
        summary["fold0_W4"][name]={metric:float(group.loc[name]) for metric,group in
               ((m,principal.loc[m]) for m in principal.index.get_level_values("metric").unique()) if name in group.index}
        if name in paired.index.get_level_values("method"):
            summary["fold0_individual_branch_RMSE"][name]={str(k):float(np.sqrt(v)) for k,v in paired.loc[name].items()}
    (args.out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
