"""Replay observed ERK windows and response predictions from three raw minute archives."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np


ARCHIVES = [
    ("/root/autodl-tmp/lcw_stages_20261202/research/2026-12-02-staged-world/sequence/durations.npz",
     "359d1f6659a32e46202b1e5379ef3f75f85bec491d44b1844b50428805bda551"),
    ("/root/autodl-tmp/lcw_state_reuse_20261202/pulses/panel.npz",
     "b8c5746420dd1aebc3c1f069fe589df624faa2e1ec94e5aec35bf50c17b49e91"),
    ("/root/autodl-tmp/lcw_state_reuse_20261202/pulses/complement-panel.npz",
     "f7ba3a7259a8363528c485402f7273677f47be6db0d9f94fb01d37709b47ba19"),
]


def read_windows(files):
    """Recover the pulse train and matching decisions independently of the previous loader."""
    rows=[]
    bits=np.array([int(x) for x in "1011010011110000101"])
    for slot,path in enumerate(files):
        with np.load(path,allow_pickle=False) as f:
            for name in sorted(k[:-2] for k in f.files if k.endswith("_y")):
                if slot:
                    w,r,v=10,int(name[1:]),slot
                else:
                    w,r,v=map(lambda i:int(i[1:]),name.split("_"))
                y,clock,lamp,track=[f[name+"_"+s] for s in ("y","time","light","track")]
                b=1-bits if v==2 else bits
                assert len(set(track))==len(track)==len(y)
                assert (np.diff(clock)==1).all()
                span=18*w+1
                # Match the entire sampled pulse pattern, including dark minutes.
                windows=np.lib.stride_tricks.sliding_window_view(lamp,span)
                matches=np.flatnonzero((windows[:,::w]==b).all(1)&(windows.sum(1)==b.sum()))
                start,=matches[(matches>w)&(matches<=len(lamp)-19*w)]
                pairs=[(i,j) for i,j in combinations(range(2,18),2) if j-i>=2 and
                       (b[i-2:i+1]==b[j-2:j+1]).all() and b[i+1]!=b[j+1]]
                assert len(pairs)==6
                for k,pair in enumerate(pairs):
                    indices=start+w*np.array(sorted(pair,key=lambda i:b[i+1]))
                    assert lamp[indices+w].tolist()==[0,1]
                    readings=[]
                    for depth in range(3):
                        idx=indices[:,None]+w*depth+np.array([-1,w//2-w,-w-1])
                        readings.append(y[:,idx].astype(float))
                    x,m,e=readings
                    e=e[...,:2]
                    ok=np.isfinite(x).all((1,2))&np.isfinite(m).all((1,2))&np.isfinite(e).all((1,2))
                    cov=[]
                    for h in range(2):
                        arms=[]
                        for i in indices+h*w:
                            lags=i-np.nonzero(lamp[:i])[0]
                            arms.append([lamp[i],w/10.,lamp[i-w],min(60,lags.min(initial=60))/30.,np.exp(-lags/12.).sum()])
                        cov.append(np.broadcast_to(arms,(int(ok.sum()),2,5)))
                    code=int(b[pair[0]-2:pair[0]+1]@np.array([4,2,1]))
                    diff=e[ok]-x[ok,...,:1]
                    rows.append(dict(panel=f"p{w}_r{r}_v{v}",r=r,w=w,v=v,k=k,code=code,minutes=clock[indices].tolist(),
                                     ids=np.flatnonzero(ok),x=x[ok],m=m[ok],truth=diff[:,1]-diff[:,0],a=cov[0],b=cov[1]))
    return rows


def features(z,c):
    current,middle,past=z.T
    pulse,width,previous,age,hist=c.T
    d,e=current-middle,current-past
    return np.array([np.ones(len(z)),current,d,e,pulse,width,previous,age,hist,pulse*width,pulse*previous,
                     pulse*age,pulse*hist,width*d,width*e,pulse*current,pulse*d,pulse*e,np.tanh(d)*e]).T


def step(x,c,weight):
    shape=x.shape[:-1]
    orig=x[...,:1]
    delta=(features(x.reshape(-1,3),c.reshape(-1,5))@weight).reshape(*shape,2)
    return np.concatenate((orig+delta,orig),axis=-1)


def branch(m,schedule,weight,anchor):
    end=step(m,schedule,weight)[...,:2]-anchor
    return end[:,1]-end[:,0]


def core(row,weights,stage_idx,direct_idx):
    z=(row["x"]-weights["location"])/weights["scale"]
    a,b=row["a"],row["b"]
    f=features(z.reshape(-1,3),a.reshape(-1,5))
    g=features(z.reshape(-1,3),b.reshape(-1,5))
    matrix=np.c_[f,g[:,1:],b[...,0].reshape(-1,1)*f]
    direct=(matrix@weights[f"direct_{direct_idx}"]).reshape(len(z),2,2)
    coef=weights[f"staged_{stage_idx}"]
    m=step(z,a,coef)
    return {"staged":branch(m,b,coef,z[...,:1])*weights["scale"],
            "direct":(direct[:,1]-direct[:,0])*weights["scale"]}, z, m


def rmse(error):
    return np.sqrt((error**2).mean(0)).mean()


def macro(rows):
    values=defaultdict(lambda:defaultdict(list))
    for row,score in rows:
        values[row["r"]][row["w"]].append(score)
    return np.mean([np.mean([np.mean(scores) for scores in by.values()]) for by in values.values()])


def main(args):
    report=json.loads((args.out/"scores.json").read_bytes())
    inputs=[args.durations,args.first,args.second]
    for label,path,(_,digest) in zip(("durations","first","second"),inputs,ARCHIVES):
        assert sha256(path.read_bytes()).hexdigest()==digest==report["input_sha256"][label]
    assert sha256(Path(__file__).with_name("check.py").read_bytes()).hexdigest()==report["current_code_sha256"]
    maxerr=defaultdict(float)
    counts=defaultdict(int)
    def compare(stage,a,b):
        a,b=np.asarray(a),np.asarray(b)
        assert a.shape==b.shape,(stage,a.shape,b.shape)
        error=float(abs(a-b).max())
        assert np.isfinite(error) and error<2e-8,(stage,error)
        maxerr[stage]=max(error,maxerr[stage])
        counts[stage]+=1
    all_rows=read_windows(inputs)
    train=[s for s in all_rows if s["r"] in (1,2)]
    dev=[s for s in all_rows if s["r"]==3]
    test=[s for s in all_rows if s["r"] in (4,5)]
    assert [len(train),len(dev),len(test)]==[36,18,96]
    assert len({(s["panel"],s["k"]) for s in all_rows})==150
    with np.load(args.out/"weights.npz",allow_pickle=False) as f:
        weights=dict(f)
    location,scale=weights["location"],weights["scale"]
    starts=np.concatenate([s["x"] for s in train]).reshape(-1,3)
    compare("location",np.mean(starts),location)
    compare("location",np.std(starts),scale)
    starts=(starts-location)/scale
    assert report["strengths"]==[0.,.25,1.,4.]
    dev_values={"staged":[],"direct":[]}
    for idx,strength in enumerate(report["strengths"]):
        scores=defaultdict(list)
        for s in dev:
            out,_,_=core(s,weights,idx,idx)
            for method,estimate in out.items():
                scores[method].append((s,rmse(estimate-s["truth"])))
        assert report["development"][idx]["strength"]==strength
        for method,group in scores.items():
            value=macro(group)
            compare("development",value,report["development"][idx][method])
            dev_values[method].append(value)
    idx,didx=[int(np.argmin(dev_values[k])) for k in ("staged","direct")]
    assert report["selected"]==dict(staged=report["strengths"][idx],direct=report["strengths"][didx])
    records={(s["panel"],s["pair"]):s for s in report["rows"]}
    means=defaultdict(list)
    for s in train:
        means[s["w"],s["code"]].append(s["truth"])
    coef=weights[f"staged_{idx}"]
    replayed=defaultdict(list)
    with np.load(args.out/"predictions.npz",allow_pickle=False) as saved:
        for s in test:
            tag=f'{s["panel"]}_k{s["k"]}_'
            row=records[s["panel"],s["k"]]
            truth=s["truth"]; n=len(truth)
            assert (s["minutes"],s["w"],s["v"],s["r"],s["code"],n)==(
                row["minutes"],row["width"],row["view"],row["rep"],row["prefix"],row["cells"])
            compare("cells",s["ids"],saved[tag+"cell"])
            compare("truth",truth,saved[tag+"truth"])
            values,z,m=core(s,weights,idx,didx)
            base=core(s,weights,0,0)[0]
            values.update({k+"_zero_penalty":v for k,v in base.items()})
            anchor=z[...,:1]
            change=m[...,:2]-anchor
            def apply(lev,delta):
                mid=np.concatenate([lev+delta,lev],axis=-1)
                return branch(mid,s["b"],coef,lev)*scale
            values["restart"]=branch((s["m"]-location)/scale,s["b"],coef,anchor)*scale
            values["no_update"]=apply(anchor,0*change)
            cm=np.stack([(step(starts,np.broadcast_to(s["a"][0,j],(len(starts),5)),coef)[:,:2]-starts[:,:1]).mean(0)
                         for j in (0,1)])
            values["common_update"]=apply(anchor,cm)
            cv=np.stack([np.concatenate(means[w,s["code"]]).mean(0) for w in (5,10,15)])
            values["mean"]=np.tile([np.interp(s["w"],[5,10,15],cv[:,j]) for j in (0,1)],(n,1))
            values["zero"]=np.zeros_like(truth)
            scores={}
            for method,p in values.items():
                compare("prediction",p,saved[tag+method])
                err=p-truth
                scores[method]=rmse(err)
                if method in ("staged","direct","mean"):
                    scores[method+"_within_window"]=rmse(err-err.mean(0))
            for method in ("swap_start_level","swap_update"):
                total=np.zeros_like(truth)
                for shift in range(1,n):
                    # One cyclic shift per alternative, separately preserving both arms.
                    if method=="swap_update": alternate=apply(anchor,np.roll(change,shift,axis=0))
                    else: alternate=apply(np.roll(anchor,shift,axis=0),change)
                    total+=(alternate-truth)**2
                mse=total/(n-1)
                compare("exchanges",mse,saved[tag+method+"_mse"])
                scores[method]=np.sqrt(mse.mean(0)).mean()
            assert scores.keys()==report["macro"].keys()
            for method,val in scores.items():
                compare("row_score",val,row[method])
                replayed[method].append((s,val))
    for method,group in replayed.items():
        compare("macro",macro(group),report["macro"][method])
        for rep in ("4","5"):
            compare("macro",macro([item for item in group if item[0]["r"]==int(rep)]),report["by_repeat"][rep][method])
    result=dict(raw_sha256=report["input_sha256"], development_window_pairs=len(dev), held_window_pairs=len(test),
                held_panels=len({s["panel"] for s in test}), paired_track_windows=sum(len(s["ids"]) for s in test),
                selected=report["selected"], comparisons=counts,max_abs_error=maxerr)
    (args.out/"verification.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(json.dumps(result,indent=2),flush=True)


if __name__=="__main__":
    parser=ArgumentParser()
    for label,(path,_) in zip(("durations","first","second"),ARCHIVES):
        parser.add_argument("--"+label,type=Path,default=Path(path))
    parser.add_argument("--out",type=Path,required=True)
    main(parser.parse_args())
