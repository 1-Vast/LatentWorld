"""Evaluate 48 h matched-dose functional menus without access to their doublet RNA endpoint."""
import json
from pathlib import Path
import numpy as np
import openpyxl
import combinations as c
import transport as t

NAMES={"Tamoxifen":"T","Mefloquine":"M","Withaferin A":"W"}
DOSES={"T":20,"M":10,"W":5}


def pair(sa,sb):
    return next(p for p in c.PAIRS if set(p)=={sa,sb})


def measured():
    fun={};alt={}
    for number in (3,5):
        book=openpyxl.load_workbook(f"raw/viability{number}.xlsx",read_only=True,data_only=True)
        if number==3:
            for r in book["Combinations"].values:
                if r[0] not in ("CTG","InCell") or float(r[2])!=48 or r[1] not in NAMES or r[7] not in NAMES:continue
                a,b=NAMES[r[1]],NAMES[r[7]]
                if float(r[3])!=DOSES[a] or float(r[8])!=DOSES[b]:continue
                table=fun if r[0]=="CTG" else alt
                table["mcf",pair(a,b)]=[float(r[14]),float(r[12]),float(r[17])]
        else:
            for sheet in book:
                for r in sheet.values:
                    if r[9] not in NAMES or r[12] not in NAMES:continue
                    a,b=NAMES[r[9]],NAMES[r[12]]
                    if float(r[10])!=DOSES[a] or float(r[13])!=DOSES[b]:continue
                    fun["lncap",pair(a,b)]=[float(r[17]),float(r[16]),float(r[18])]
        book.close()
    assert len(fun)==6 and len(alt)==3
    return fun,alt


def score(values,ys):
    values=np.array(values);ys=np.array(ys)
    chosen=values>=max(values)-1e-10
    return dict(regret=float(max(ys)-ys[chosen].mean()),maximizers=[c.PAIRS[j] for j in np.flatnonzero(chosen)],
                observed_best=c.PAIRS[np.argmax(ys)],rmse=c.rmse(values-ys))


def feat(D,k,p=None):
    line,drug=k
    a,b=(D[line,j][-1] for j in drug)
    corr=np.corrcoef(a,b)[0,1]
    out=[corr,c.rmse(a)+c.rmse(b),c.rmse(a+b)]
    if p is not None:out.extend([c.rmse(p),c.rmse(p-a-b),p.mean()])
    return np.array(out)


def head(x,y,q):
    x=np.stack(x);q=np.stack(q)
    mean,sd=x.mean(0),np.maximum(x.std(0),1e-4)
    x=(x-mean)/sd;q=(q-mean)/sd
    return y.mean()+ q@np.linalg.solve(x.T@x+len(x)*np.eye(x.shape[1]),x.T@(y-y.mean()))


def run():
    D,_,_=c.load()
    fun,alt=measured();output={}
    weights={}
    for mode in ("parallel library","12h cutoff"):
        x=t.cutoff(D,mode)
        output[mode]={}
        for line in c.LINES:
            tr=[k for k in fun if k[0]!=line]
            te=[(line,p) for p in c.PAIRS]
            # A training culture's joint readout is masked when constructing its own state.
            forecasts={k:t.one(x,[z for z in tr if z!=k],k)[0] for k in tr}
            forecasts.update({k:t.one(x,tr,k)[0] for k in te})
            y=np.array([fun[k][0] for k in tr])
            truth=np.array([fun[k][0] for k in te]);bliss=np.array([fun[k][1] for k in te])
            train_bliss=np.array([fun[k][1] for k in tr])
            gold_eob=np.array([fun[k][2] for k in te])
            pred={"common":np.repeat(y.mean(),3),"Bliss":bliss}
            pred["other background, same pair"]=np.array([fun[next(z for z in tr if z[1]==k[1])][0] for k in te])
            train_eob=np.array([fun[k][2] for k in tr])
            eob_pred={"zero":np.zeros(3),"other background, same pair":
                      np.array([fun[next(z for z in tr if z[1]==k[1])][2] for k in te])}
            # This untrained literature control uses only single-drug transcriptomic similarity.
            rank_corr=np.array([feat(x,k)[0] for k in te])
            panel={"correlation rank only":{kk:vv for kk,vv in score(rank_corr,truth).items() if kk!="rmse"}}
            for m in ("direct single","direct","predicted carry","predicted frozen","predicted transport",
                      "observed transport","direct restart","observed 12h"):
                def ff(k):
                    if m=="direct single":return feat(x,k)
                    if m=="observed 12h":return feat(x,k,x[k][-2])
                    return feat(x,k,forecasts[k][m])
                A=[ff(k) for k in tr];Q=[ff(k) for k in te]
                pred[m]=head(A,y,Q)
                pred[m+" plus Bliss"]=bliss+head(A,y-train_bliss,Q)
                eob_pred[m]=head(A,train_eob,Q)
            for m,v in pred.items():
                panel[m]=score(v,truth)
                if m.endswith(" plus Bliss") or m=="Bliss":
                    panel[m]["excess_over_Bliss_rmse"]=c.rmse(v-bliss-gold_eob)
                if line=="mcf":
                    panel[m]["secondary_imaging_regret"]=score(v,[alt[k][0] for k in te])["regret"]
                weights[f"{mode}/{line}/{m}"]=v
            panel["excess_over_Bliss_menu"]={m:score(v,gold_eob) for m,v in eob_pred.items()}
            for m,v in eob_pred.items():
                weights[f"{mode}/{line}/excess/{m}"]=v
            output[mode][line]=panel
    Path("function.json").write_text(json.dumps(dict(measured={":".join(k):v for k,v in fun.items()},
        imaging={":".join(k):v for k,v in alt.items()},results=output),indent=2))
    np.savez_compressed("function-predictions.npz",**weights)


if __name__=="__main__":run()
