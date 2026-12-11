"""Exploratory selective expansion with equal capacity for the memoryless control."""
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.optimize import minimize
from residence import observed_bags,external,train_observer,prefit,EDGES,rows_by_origin,unitweights,expm,measures


def relative_s(s):
    return s/s.sum(1,keepdims=True)


def run(panel,d,c,y):
    s,Y,_=train_observer(d,c,y)
    n,K,_=s.shape
    times=d["time"];idx={(v,int(t)):i for i,(v,t) in enumerate(zip(d["ids"],times))}
    edges=[]
    for t,t2 in zip(d["days"],d["days"][1:]):
        for v in np.unique(d["ids"][d["split"]=="train"]):
            if (v,t) in idx and (v,t2) in idx:edges.append((idx[v,t],idx[v,t2]))
    i,j=np.array(edges).T;h=times[j]-times[i];unit=np.median(h)
    W=unitweights(d["group"][i])
    rows={};summary=defaultdict(lambda:defaultdict(list))
    for name,k,free in (("age",3,False),("memoryless",1,False),("free memoryless",1,True)):
        result=prefit(d,s,Y,EDGES[panel],k,free);G=result["matrix"]*unit
        x=s if k==3 else s.sum(2,keepdims=True);x=x.reshape(n,-1)
        def gen(par):
            # Subtracting the same growth exponent from all states cancels after normalization.
            gamma=np.r_[par,0.]
            return G+np.diag(np.repeat(gamma-gamma.max(),k))
        def err(par):
            q=gen(par);p=np.zeros((len(i),K))
            for interval in np.unique(h):
                r=h==interval
                p[r]=relative_s((x[i[r]]@expm(q*interval/unit)).reshape(-1,K,k).sum(2))
            return W@np.mean((p-Y[j])**2,axis=1)+.001*np.mean(par**2)
        opt=minimize(err,np.zeros(K-1),method="L-BFGS-B",bounds=[(-3,3)]*(K-1),options={"ftol":1e-13})
        q=gen(opt.x)
        rows[name+" rates per scaled interval"]=opt.x.tolist()
        for days,window in rows_by_origin(d):
            a,b,c=window.T
            tr=np.where(d["split"][a]=="train")[0];te=np.where(d["split"][a]=="test")[0]
            h1=(days[1]-days[0])/unit;h2=(days[2]-days[1])/unit
            edge=relative_s(x[a]@expm(q*h1));terminal=expm(q*h2)
            end=relative_s((edge@terminal).reshape(-1,K,k).sum(2))
            choices={name:end}
            if k>1:
                wm=unitweights(d["group"][a[tr]])
                em=(wm@edge[tr]).reshape(K,k)
                form=em/em.sum(1,keepdims=True)
                rest=(edge.reshape(-1,K,k).sum(2)[:,:,None]*form[None,:,:]).reshape(len(edge),-1)
                choices["age reset"]=relative_s((rest@terminal).reshape(-1,K,k).sum(2))
            for key,pred in choices.items():
                e=((pred[te]-Y[c[te]])**2).mean(1)
                for g,v in zip(d["group"][a[te]],e):summary[key][str(g)].append(float(v))
    return summary,rows


def main():
    data={}
    for name in ("Cuomo","Jerber"):
        score,par=run(name,*observed_bags(name))
        data[name]={"scores":measures(score),"fits":par}
    out=defaultdict(dict);params={}
    if Path("CD34-author-classes.npz").exists():
        for donor in (13176,27678,31800,32606):
            s,r=run("CD34",*external(donor))
            for k,v in s.items():out[k].update(v)
            params[str(donor)]=r
        data["CD34"]={"scores":measures(out),"fits":params}
    Path("residence-growth.json").write_text(json.dumps(data,indent=2))
    print({p:{k:round(v["rmse"],6) for k,v in x["scores"].items()} for p,x in data.items()})


if __name__=="__main__":main()
