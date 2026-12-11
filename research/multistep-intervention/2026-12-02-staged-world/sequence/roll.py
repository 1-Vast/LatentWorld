"""Discrete four-slot state reuse with held repeat, schedule and duration."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parents[1]/"midpoint-prediction-diagnostics/2026-12-02-state-reuse/pulses"
PATTERN = "1011010011110000101"
WIDTHS = (5,10,15)
PROJECT = np.random.default_rng(231).normal(0,.7,(5,16))


@dataclass
class Panel:
    width: int
    repeat: int
    view: int
    state: np.ndarray       # 20 slot boundaries × cells × three measured coordinates
    action: np.ndarray      # actions at 19 slots
    context: np.ndarray     # width, slot, previous input, elapsed since pulse, decayed exposure


def load_panels(widths, repeats, views):
    paths = [HERE/"durations.npz",PREVIOUS/"panel.npz",PREVIOUS/"complement-panel.npz"]
    out = []
    for path in paths:
        with np.load(path,allow_pickle=False) as f:
            for w in widths:
                for r in repeats:
                    for v in views:
                        base = f"p{w}_r{r}_v{v}_" if path==paths[0] else f"r{r}_"
                        if (path!=paths[0] and (w!=10 or v!=paths.index(path))) or base+"y" not in f:
                            continue
                        light,y = f[base+"light"],f[base+"y"]
                        bits = np.array([int(c) for c in PATTERN])
                        if v==2:
                            bits = 1-bits
                        template = np.zeros(18*w+1,dtype=int)
                        template[::w] = bits
                        start, = [s for s in range(w+1,len(light)-19*w+1)
                                  if np.array_equal(light[s:s+18*w+1],template)]
                        offsets = np.array([-1,-w+w//2,-w-1])
                        idx = start+np.arange(20)[:,None]*w+offsets
                        values = y[:,idx].transpose(1,0,2).astype(float)
                        # Fix identity across all four horizons. Coverage is recorded.
                        values = values[:,np.isfinite(values).all(axis=(0,2))]
                        context, age, last, history = [], 30., 0, 0.
                        for s,a in enumerate(bits):
                            context.append([w,s,last,min(30,age),history])
                            history = (history+a)*np.exp(-w/12)
                            last,age = a,w if a else age+w
                        out.append(Panel(w,r,v,values,bits,np.asarray(context)))
    return sorted(out,key=lambda p:(p.width,p.repeat,p.view))


def design(x,a,c,anchor,groups,changes):
    y,m,p = x.T
    w,slot,prev,age,history = c.T
    d,net = y-m,y-p
    dw = (w-10)/10
    pieces = [d,a]
    if 1 in groups:
        pieces.extend(np.tanh(np.column_stack([y,d,net,a,dw])@PROJECT).T)
    if 2 in groups:
        pieces.extend([slot/19,np.sin(slot/3),np.cos(slot/3)])
    if 3 in groups:
        pieces.extend([prev,prev*a])
    if 4 in groups:
        pieces.extend([age/30,a*age/30])
    if 5 in groups:
        pieces.extend([y,a*y])
    if 6 in groups:
        pieces.extend([d*d,d*net,net*net])
    if 7 in groups:
        pieces.append(np.tanh(100*d*net))
    if 8 in groups:
        pieces.extend([a*d,a*net])
    if 9 in groups:
        pieces.extend([dw,a*dw,d*dw,net*dw])
    if 10 in groups:
        pieces.append(net)
    if 6 in changes:
        pieces.extend([d/w,net/w])
    if 7 in changes:
        t = 1-np.exp(-w/8)
        pieces.extend([t*d,t*a,t*net*a])
    if 8 in changes:
        pieces.extend([history,history*a,history*d])
    if 10 in changes:
        pieces.extend([y-anchor[:,0],m-anchor[:,1],p-anchor[:,2]])
    return np.column_stack(pieces)


def ridge(x,y,lam,weight=None):
    wt = np.ones(len(x)) if weight is None else weight/weight.mean()
    center = np.average(x,axis=0,weights=wt)
    scale = np.sqrt(np.average((x-center)**2,axis=0,weights=wt))
    scale[scale < 1e-7] = 1
    z = (x-center)/scale
    base = np.average(y,axis=0,weights=wt)
    b = np.linalg.solve((z.T*wt)@z+lam*np.eye(z.shape[1]), (z.T*wt)@(y-base))
    return lambda values: (values-center)/scale@b+base


def slots(p,starts,h):
    n = p.state.shape[1]
    return (np.repeat(p.action[starts+h],n), np.repeat(p.context[starts+h],n,axis=0))


def measured(p,starts,h):
    return p.state[starts+h].reshape(-1,3)


def examples(p,model=None,depth=0):
    s = np.arange(19-depth)
    anchor = measured(p,s,0)
    x = anchor
    for h in range(depth):
        x = model(x,*slots(p,s,h),anchor)
    a,c = slots(p,s,depth)
    return x,a,c,anchor,measured(p,s,depth+1)[:,:2]


def fit(samples,groups,changes):
    x,a,c,anchor,y = [np.concatenate(v) for v in zip(*samples)]
    d = design(x,a,c,anchor,groups,changes)
    wt = None
    if 5 in changes:
        _,idx,counts = np.unique(np.column_stack([c[:,0],a]),axis=0,return_inverse=True,return_counts=True)
        wt = 1/counts[idx]
    delta = y-x[:,:1]
    predict = ridge(d,delta,48 if 1 in changes else 4,wt)
    limit = np.quantile(np.abs(delta),.99,axis=0)
    def step(x,a,c,anchor):
        move = predict(design(x,a,c,anchor,groups,changes))
        if 9 in changes:
            move = np.clip(move,-limit,limit)
        return np.column_stack([x[:,:1]+move,x[:,0]])
    return step,d.shape[1]


def train(panels,groups,changes):
    real = [examples(p) for p in panels]
    generated = []
    depths = {k-1 for k in (2,3,4) if k in changes}
    if 10 in changes:
        depths.add(1)
    if depths:
        for r in sorted({p.repeat for p in panels}):
            teacher,_ = fit([examples(p) for p in panels if p.repeat!=r],groups,changes-{10})
            for p in panels:
                if p.repeat==r:
                    generated.extend(examples(p,teacher,n) for n in sorted(depths))
    return fit(real+generated,groups,changes)


def rollout(model,p,kind="open"):
    starts = np.arange(16)
    x = anchor = measured(p,starts,0)
    steps = []
    for h in range(4):
        if h and kind=="restart":
            x = measured(p,starts,h)
        elif h and kind=="swap":
            # A single swap immediately before the reported endpoint at each horizon.
            cell_shape = (len(starts),p.state.shape[1],3)
            exchanged = np.roll((x-anchor).reshape(cell_shape),1,axis=1).reshape(-1,3)+anchor
        a,c = slots(p,starts,h)
        new = model(x,a,c,anchor)
        if h and kind=="swap":
            scored = model(exchanged,a,c,anchor)
        else:
            scored = new
        steps.append(scored[:,:2])
        x = new
    return np.stack(steps,axis=1)


def outcomes(p):
    return np.stack([measured(p,np.arange(16),h)[:,:2] for h in range(1,5)],axis=1)


def metric(p,pred):
    error = (pred-outcomes(p))**2
    result = []
    starts = np.arange(16)
    for h in range(4):
        code = p.action[starts+h].copy()
        if h:
            code += 2*p.action[starts+h-1]
        code = np.repeat(code,p.state.shape[1])
        result.append(float(np.mean([np.sqrt(error[code==k,h].mean(0)) for k in np.unique(code)])))
    return result


def pack(panels,values):
    return {f"p{p.width}_r{p.repeat}_v{p.view}":v for p,v in zip(panels,values)}


def macro(panels,values):
    # Equal weight across durations even when a particular width lacks repeat 5.
    return float(np.mean([np.mean([v for p,v in zip(panels,values) if p.width==w])
                          for w in sorted({p.width for p in panels})]))


def develop():
    fit_p = load_panels(WIDTHS,(1,2),(1,))
    dev = load_panels(WIDTHS,(3,),(1,))
    assert len(fit_p)==6 and len(dev)==3
    def evaluate(groups,changes):
        step,count = train(fit_p,groups,changes)
        vals = [metric(p,rollout(step,p)) for p in dev]
        return macro(dev,vals),count,pack(dev,vals)
    g,c = set(range(1,11)),set()
    base,n,by = evaluate(g,c)
    log = [{"line":"start","i":0,"score":base,"features":n,"by":by}]
    best = base
    for line in ("simplify","reuse"):
        for i in range(1,11):
            ng,nc = (g-{i},c) if line=="simplify" else (g,c|{i})
            value,n,by = evaluate(ng,nc)
            keep = value <= min(base,best)*1.01 if line=="simplify" else value < best
            log.append(dict(line=line,i=i,parent=best,score=value,accept=keep,features=n,by=by,
                            groups=sorted(ng),changes=sorted(nc)))
            if keep:
                g,c,best = ng,nc,value
        if line=="simplify":
            simple = sorted(g)
    write("development.json",dict(rounds=log,simple=simple,groups=sorted(g),changes=sorted(c)))
    print(base,best,simple,sorted(c),flush=True)


def direct_x(p,starts,h):
    anchor = measured(p,starts,0)
    a,c = slots(p,starts,0)
    parts = [design(anchor,a,c,anchor,set(range(1,11)),{6,7,8})]
    # Direct endpoint knows every intervening scheduled input and its position.
    for k in range(h+1):
        u,_ = slots(p,starts,k)
        parts.extend([u[:,None],u[:,None]*anchor,u[:,None]*c[:,:1]])
    code = sum(slots(p,starts,k)[0]*(2**k) for k in range(h+1)).astype(int)
    parts.append(np.eye(2**(h+1))[code])
    return np.column_stack(parts)


def write(name,obj):
    (HERE/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf8")


def score():
    cfg = json.loads((HERE/"development.json").read_text())
    ft = load_panels(WIDTHS,(1,2,3),(1,))
    test = load_panels((3,5,7,10,15),(4,5),(1,2))
    result,arrays = {},{}
    for name,g,c in [("full",range(1,11),()),("simple",cfg["simple"],()),
                     ("retained",cfg["groups"],cfg["changes"])]:
        model,_ = train(ft,set(g),set(c))
        for kind in (("open","restart","swap") if name=="retained" else ("open",)):
            tag = name if kind=="open" else kind
            preds = [rollout(model,p,kind) for p in test]
            result[tag] = pack(test,[metric(p,v) for p,v in zip(test,preds)])
            for key,pred in pack(test,preds).items():
                arrays[tag+"_"+key] = pred.astype(np.float32)
    direct = [[] for p in test]
    for h in range(4):
        xs,ys = [],[]
        for p in ft:
            starts = np.arange(19-h)
            xs.append(direct_x(p,starts,h));ys.append(measured(p,starts,h+1)[:,:2]-measured(p,starts,0)[:,:1])
        reg = ridge(np.vstack(xs),np.vstack(ys),48)
        for path,p in zip(direct,test):
            s = np.arange(16)
            path.append(reg(direct_x(p,s,h))+measured(p,s,0)[:,:1])
    for tag,preds in [("direct",[np.stack(a,axis=1) for a in direct]),
                      ("carry",[np.broadcast_to(measured(p,np.arange(16),0)[:,:1,None],
                                                outcomes(p).shape) for p in test])]:
        result[tag] = pack(test,[metric(p,v) for p,v in zip(test,preds)])
        for k,v in pack(test,preds).items():
            arrays[tag+"_"+k]=v.astype(np.float32)
    write("scores.json",dict(scores=result,coverage=pack(test,[p.state.shape[1] for p in test]),
                             source="true minute-indexed measurements"))
    np.savez_compressed(HERE/"predictions.npz",**arrays)
    print({m:round(macro(test,list(v.values())),6) for m,v in result.items()})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("develop","score"))
    stage=parser.parse_args().stage
    (develop if stage=="develop" else score)()
