"""Twenty development comparisons for a shared latent transition on LARRY sisters."""
import argparse
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


DATA = Path("/root/autodl-tmp/lcw_stage3_evidence_20261202c/inputs/eval-panel.npz")
V4 = Path("/root/autodl-tmp/lcw_v4_integration_20261202/run")
DIGEST = "853f3eab60a2a0f1fed28ef7529335fb4d5542f86e5a132fcb27fbe7adfa5719"
HOURS = 48.
UPDATES = 48


@dataclass(frozen=True)
class Config:
    rank: int = 8
    anchor: float = 0.
    interaction: float = 0.
    contrast: float = .15
    stabilize_scale: bool = False
    align: float = 0.
    carry: float = .15
    auxiliary: float = 0.
    huber: bool = False
    denoise_input: bool = False
    restart: float = 0.
    dropout: float = 0.
    geometry: float = 0.
    mean_penalty: float = 0.
    direction: float = 0.
    balance_genes: bool = False
    reconstruct: float = 0.
    start_clock: bool = False
    compose: float = 0.
    amplitude: float = 1.


# Each proposal changes one setting from the most recent accepted configuration.
ROUNDS = [
    ("anchor", .5), ("interaction", .5), ("contrast", 1.0), ("stabilize_scale", True),
    ("align", .3), ("carry", .65), ("auxiliary", .35), ("huber", True),
    ("denoise_input", True), ("restart", .4), ("dropout", .18), ("geometry", .15),
    ("rank", 4), ("mean_penalty", .4), ("direction", .15), ("balance_genes", True),
    ("reconstruct", .3), ("start_clock", True), ("compose", .5), ("amplitude", .55),
]


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8")


def load(path):
    if sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Expected the frozen 128-gene panel")
    with np.load(path, allow_pickle=False) as f:
        ids, count, x = f["clone"], f["count"], f["x"]
        start = count[:, 0] > 0
        mid = (count[:, [1, 2]] > 0).all(1)
        end = (count[:, [3, 4]] > 0).all(1)
        keep = start & (mid | end)
        ids, mid, end = ids[keep], mid[keep], end[keep]
        fold = np.zeros(len(ids), int)
        strata = 2*mid+end
        for level in np.unique(strata):
            rows = np.flatnonzero(strata == level)
            rows = sorted(rows, key=lambda i: sha256(f"v4-outer/{ids[i]}".encode()).digest())
            fold[rows] = np.arange(len(rows)) % 5
        assert end.sum() == 44 and mid.sum() == 114 and (end & mid).sum() == 15
        return ids, mid, end, fold, x[keep].astype(np.float64), f["arms"], f["gene"]


def tensor(x):
    return torch.as_tensor(x, dtype=torch.float32)


class Transition(nn.Module):
    """Use group RNA as an observed origin, with two exchangeable branch executions."""
    def __init__(self, config, x, mid, end):
        super().__init__()
        self.c = config
        g, k = x.shape[-1], config.rank
        self.enc = nn.Linear(g, k)
        self.dynamics = nn.Linear(k, k)
        self.condition = nn.Linear(3, k)
        self.gate = nn.Linear(k, k)
        self.decode = nn.Linear(k, g)
        self.aux = nn.Linear(k, g)
        self.register_buffer("xmean", tensor(x[:, 0].mean(0)))
        self.register_buffer("mmean", tensor(x[mid, 1:3].mean(0)))
        self.register_buffer("emean", tensor(x[end, 3:5].mean(0)))
        sd = x[:, 0].std(0)
        if config.stabilize_scale:
            sd = np.sqrt(.75*sd**2 + .25*np.median(sd)**2)
        scale = np.maximum(sd, .05)
        self.register_buffer("scale", tensor(scale))
        _, _, basis = np.linalg.svd((x[:, 0]-x[:, 0].mean(0))/scale, full_matrices=False)
        self.register_buffer("basis", tensor(basis[:min(16, len(basis))].T))
        dev = x[end, 3:5].std(0).mean(0)
        self.register_buffer("gene_weight", tensor(np.median(dev)/np.maximum(.25*np.median(dev),dev+1e-8)).clamp(.33,3))

    def encode(self, x, center):
        v = (x-center)/self.scale
        if self.c.denoise_input:
            v = (v @ self.basis) @ self.basis.T
        v = F.dropout(v, self.c.dropout, training=self.training)
        return self.enc(v).tanh() + self.c.anchor * (v @ self.basis[:, :self.c.rank]).tanh()

    def step(self, z, start, elapsed):
        # The protocol attaches -1/+1 to the two recorded arms in archive order.
        sign = z.new_tensor([-1., 1.]).view(1, 2, 1).expand(len(z), -1, -1)
        time = torch.full_like(sign, elapsed/HOURS)
        clock = torch.full_like(sign, start/HOURS if self.c.start_clock else 0.)
        state = self.dynamics(z) + self.condition(torch.cat((sign,time,clock), -1))
        state = state + self.c.interaction * sign * self.gate(z)
        return self.c.carry*z + state.tanh()

    def paths(self, x):
        origin = self.encode(x,self.xmean)[:,None].expand(-1,2,-1)
        z4 = self.step(origin,48.,48.)
        return origin,z4,self.step(z4,96.,48.),self.step(origin,48.,96.)

    def endpoint(self, z):
        return self.emean + self.c.amplitude*self.decode(z)


def difference(a):
    return a[:, 0] - a[:, 1]


def train_model(x, mid, end, c, route, seed):
    # Only fitting-pool observations enter this function.
    torch.manual_seed(seed)
    model = Transition(c,x,mid,end)
    opt = torch.optim.AdamW(model.parameters(), lr=.006, weight_decay=.02)
    x = tensor(x)
    both = mid & end
    for _ in range(UPDATES):
        origin,z4,open_z,direct_z = model.paths(x[:,0])
        estimate = model.endpoint(open_z if route == "open" else direct_z)
        observed4, observed6 = x[mid,1:3],x[end,3:5]
        predicted4 = model.mmean + model.decode(z4[mid])
        weight = model.gene_weight if c.balance_genes else 1.
        def error(a,b):
            loss = F.smooth_l1_loss(a,b,reduction="none",beta=.5) if c.huber else (a-b).square()
            return (loss*weight).mean()
        pred_diff, real_diff = difference(estimate[end]), difference(observed6)
        loss = error(predicted4,observed4)+error(estimate[end],observed6)+c.contrast*error(pred_diff,real_diff)
        if c.align or c.geometry:
            teacher = model.encode(observed4,model.mmean).detach()
            latent = z4[mid]
            loss = loss+c.align*(latent-teacher).square().mean()
            if c.geometry:
                a = F.normalize(difference(latent), dim=-1)
                b = F.normalize(difference(teacher), dim=-1)
                loss = loss+c.geometry*(a@a.T-b@b.T).square().mean()
        if c.auxiliary:
            loss = loss+c.auxiliary*error(difference(model.aux(z4[end])),real_diff-difference(model.emean[None]))
        if c.restart:
            measured = model.encode(x[both,1:3],model.mmean)
            restarted = model.endpoint(model.step(measured,96.,48.))
            loss = loss+c.restart*error(restarted,x[both,3:5])
        if c.mean_penalty:
            loss = loss+c.mean_penalty*error(estimate[end].mean(0),model.emean)
        if c.direction:
            common = difference(model.emean[None])
            loss = loss+c.direction*(1-F.cosine_similarity(pred_diff-common,real_diff-common)).mean()
        if c.reconstruct:
            loss = loss+c.reconstruct*error(model.decode(origin[:,0]),x[:,0]-model.xmean)
        if c.compose:
            loss = loss+c.compose*error(model.endpoint(open_z),model.endpoint(direct_z))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
        opt.step()
    return model.eval()


@torch.no_grad()
def predict(model,start,route):
    _, z4, open_z, direct_z = model.paths(tensor(start))
    y = difference(model.endpoint(open_z if route == "open" else direct_z))
    return y.numpy().astype(float), z4


def rmse(a,b):
    return np.sqrt(((a-b)**2).mean(-1))


def ridge(x,y,q):
    center=x.mean(0)
    scale=np.maximum(x.std(0),.05)
    z=(x-center)/scale
    k=z@z.T/x.shape[1]
    return y.mean(0)+(q-center)/scale@z.T/x.shape[1]@np.linalg.solve(k+4.*np.eye(len(z)),y-y.mean(0))


@torch.no_grad()
def probes(model,z4,rawmid,midok):
    def continuation(z):
        return difference(model.endpoint(model.step(z,96.,48.))).numpy().astype(float)
    n=len(z4)
    common=z4.mean(1,keepdim=True)
    dev=z4-common
    swapped=np.stack([continuation(z4[j].expand(n,-1,-1)) for j in range(n)],axis=1)
    diff_swap=np.stack([continuation(common+dev[j]) for j in range(n)],axis=1)
    measured=np.full((n,model.emean.shape[-1]),np.nan)
    measured[midok]=continuation(model.encode(tensor(rawmid[midok]),model.mmean))
    return dict(swap_pred=swapped,contrast_swap_pred=diff_swap,observed_restart=measured,
                predicted_mid=(model.mmean+model.decode(z4)).numpy())


def tune(x,mid,end,fold,ids,f,route,out):
    pool=(fold!=f)&(fold!=(f+1)%5)
    dev=(fold==(f+1)%5)&end
    truth=difference(x[dev,3:5])
    c=Config()
    records=[]
    traces={}
    def proposal(conf):
        m=train_model(x[pool],mid[pool],end[pool],conf,route,3100+f)
        return predict(m,x[dev,0],route)[0]
    incumbent=proposal(c)
    traces["base"]=incumbent.copy()
    for i,(key,val) in enumerate(ROUNDS,1):
        candidate=replace(c,**{key:val})
        pred=proposal(candidate)
        activity=float(np.abs(pred-incumbent).max())
        loss=float(rmse(pred,truth).mean())
        parent=float(rmse(incumbent,truth).mean())
        assert activity>1e-10 and np.isfinite(loss),(i,route,activity,loss)
        accept=loss<parent-1e-10
        records.append(dict(round=i,setting=key,value=val,config=asdict(candidate),parent=parent,
                            candidate=loss,activity=activity,accept=accept))
        traces[f"r{i:02}"]=pred
        if accept:
            c,incumbent=candidate,pred
    np.savez_compressed(out/f"{route}-dev.npz",ids=ids[dev],y=truth,**traces)
    dump(out/f"{route}-trace.json",records)
    return c


def paired(d):
    d=d[np.isfinite(d)]
    seed=np.random.default_rng(481)
    draw=seed.choice(d,(5000,len(d)),replace=True)
    return dict(n=len(d),difference=float(d.mean()),wins=int((d < -1e-10).sum()),
                ties=int((abs(d)<=1e-10).sum()),ci95=np.quantile(draw.mean(1),[.025,.975]).tolist())


def run(args):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    ids,mid,end,fold,x,arms,genes=load(args.data)
    args.out.mkdir(parents=True,exist_ok=True)
    dump(args.out/"receipt.json",dict(data_sha=DIGEST,script_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
         torch=str(torch.__version__),numpy=np.__version__,updates=UPDATES,rounds=ROUNDS,arms=arms.tolist()))
    configs={}
    for f in range(5):
        out=args.out/f"fold{f}"
        out.mkdir(exist_ok=True)
        configs[f]={a:tune(x,mid,end,fold,ids,f,a,out) for a in ("open","direct")}
        print("development",f,flush=True)
    dump(args.out/"frozen.json",{f:{a:asdict(c) for a,c in d.items()} for f,d in configs.items()})
    all_losses=[]
    for f in range(5):
        out=args.out/f"fold{f}"
        train=fold!=f
        hold=(fold==f)&end
        train_end=train&end
        both=train&mid&end
        eligible=mid[hold]
        real=difference(x[hold,3:5])
        ytrain=difference(x[train_end,3:5])
        p=dict(ids=ids[hold],genes=genes,y=real,mid_ok=eligible,origin=x[hold,0],
               observed_mid=np.where(eligible[:,None,None],x[hold,1:3],np.nan),
               common=np.broadcast_to(ytrain.mean(0),real.shape),train_ids=ids[train],
               ridge=ridge(x[train_end,0],ytrain,x[hold,0]))
        for route in ("open","direct"):
            c=configs[f][route]
            m=train_model(x[train],mid[train],end[train],c,route,3100+f)
            p[route],z=predict(m,x[hold,0],route)
            torch.save(m.state_dict(),out/f"{route}.pt")
            if route=="open":
                p.update(probes(m,z,x[hold,1:3],eligible))
                p["z4"]=z.numpy()
        p["v0"]=predict(train_model(x[train],mid[train],end[train],Config(),"open",3100+f),x[hold,0],"open")[0]
        matched=train_model(x[train],mid[train],end[train],configs[f]["open"],"direct",3100+f)
        p["direct_matched"]=predict(matched,x[hold,0],"direct")[0]
        torch.save(matched.state_dict(),out/"direct_matched.pt")
        p["teacher"]=np.full_like(real,np.nan)
        p["teacher"][eligible]=ridge(difference(x[both,1:3]),difference(x[both,3:5]),difference(x[hold,1:3])[eligible])
        with np.load(args.v4/f"clone-fold{f}"/"test.npz") as old:
            np.testing.assert_array_equal(old["ids"],ids[hold])
            np.testing.assert_array_equal(old["genes"],genes)
            np.testing.assert_allclose(real,old["y"][:,0])
            np.testing.assert_allclose(p["common"],old["mean"][:,0])
            for name in ("stage","direct"):
                p["v4_"+name]=old[name][:,0]
        losses={key:rmse(p[key],real) for key in ["common","ridge","v0","open","direct","direct_matched","teacher","observed_restart","v4_stage","v4_direct"]}
        for key in ("swap_pred","contrast_swap_pred"):
            matrix=rmse(p[key],real[:,None])
            np.testing.assert_allclose(matrix.diagonal(),losses["open"],atol=5e-7)
            np.fill_diagonal(matrix,np.nan)
            losses[key]=np.nanmean(matrix,axis=1)
        for key in ("teacher","observed_restart"):
            mat=rmse(p[key][None],real[:,None])
            np.fill_diagonal(mat,np.nan)
            losses[key+"_wrong"]=np.where(eligible,np.nansum(mat,axis=1)/np.maximum(np.isfinite(mat).sum(1),1),np.nan)
        np.savez_compressed(out/"test.npz",**p)
        all_losses.append(losses)
    losses={k:np.concatenate([d[k] for d in all_losses]) for k in all_losses[0]}
    metrics={k:float(np.nanmean(v)) for k,v in losses.items()}
    comparisons={k:paired(losses["open"]-losses[k]) for k in ("v0","common","direct","direct_matched","ridge","swap_pred","contrast_swap_pred","v4_stage")}
    comparisons.update({k+"_own_minus_wrong":paired(losses[k]-losses[k+"_wrong"]) for k in ("teacher","observed_restart")})
    report=dict(units=44,mid_and_end=15,rmse=metrics,comparisons=comparisons)
    dump(args.out/"results.json",report)
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=DATA)
    parser.add_argument("--v4",type=Path,default=V4)
    parser.add_argument("--out",type=Path,required=True)
    run(parser.parse_args())
