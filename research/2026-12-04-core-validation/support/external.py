"""Out-of-study population compression on MIX-seq. No clinical outcomes."""
from collections import defaultdict
from io import BytesIO
from itertools import combinations
from pathlib import Path
import csv
import json
import zipfile

import numpy as np
from scipy.io import mmread
from scipy.sparse import csr_matrix
import torch

from experiment import DRUG, PANEL, load_experiment, seed, tokens, tick
from quadrature import support_points


def samples(genes):
    raw = Path("/root/autodl-tmp/datatset/MIX-Seq/10298696.zip")
    folder = "DMSO_24hr_expt3"
    with zipfile.ZipFile(raw) as outer:
        with zipfile.ZipFile(BytesIO(outer.read(folder+".zip"))) as inner:
            def lines(name):
                return inner.read(f"{folder}/{name}").decode().splitlines()
            var = [s.split()[0].split(".")[0] for s in lines("genes.tsv")]
            bar = {s:i for i,s in enumerate(lines("barcodes.tsv"))}
            lookup = [var.index(g) for g in genes]
            pools = defaultdict(list)
            for row in csv.DictReader(lines("classifications.csv")):
                ident=row["DepMap_ID"]
                if ident.startswith("ACH-") and row["cell_quality"]=="normal":
                    pools[ident].append(bar[row["barcode"]])
            with inner.open(f"{folder}/matrix.mtx") as fp:
                mat = csr_matrix(mmread(fp).T)
    assert len(lookup)==64
    output = {}
    for ident in sorted((k for k,v in pools.items() if len(v)>=48), key=seed)[:12]:
        ix=np.sort(np.random.default_rng(seed(ident)).choice(pools[ident], min(256,len(pools[ident])),False))
        u=mat[ix]
        output[ident]=np.log1p(u[:,lookup].toarray()*1e4/np.maximum(1,np.asarray(u.sum(1)))).astype("float32")
    return output


def advance(world, state, token, event, hours):
    n=len(token[0])
    s={k:v.expand(n,*v.shape[1:]) for k,v in state.items()}
    return world.step(s,*token,event=token[0].new_full((n,),event,dtype=torch.long),
                      elapsed_hours=token[0].new_full((n,),float(hours)),
                      source_kind="contemporaneous_control" if event==1 else "pretreatment")


def restrict(state, ids):
    return dict(state,z=state["z"][:,ids],valid=state["valid"][:,ids])


def query(world,state,tok, weights=None, cells=False,event=1, hours=24):
    pieces=[]
    for j in range(0,len(tok[0]),8):
        s=advance(world,state,[a[j:j+8] for a in tok],event,hours)
        y=world.decode(s["z"])
        if not cells:
            y=y.mean(1) if weights is None else (y*weights[None,:,None]).sum(1)
        pieces.append(y)
    return torch.cat(pieces,dim=0)


def make_features(state,x,ps):
    base=ps[-1]
    return dict(contrasts=np.concatenate(ps[:2]-base[None],axis=1),
        centered_three=np.concatenate(ps-ps.mean(0),axis=1),
        reference=base, latent=state["z"][0].cpu().numpy(),rna=x,
        absolute=np.concatenate(ps[:2],axis=1), absolute_plus_ref=np.concatenate(ps,axis=1))


def means_rmse(diff):
    return float(np.sqrt(np.mean(diff.astype("float64")**2,axis=-1)).mean())


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    config=json.loads(Path("panel.json").read_text())
    d=np.load(DRUG/"wells.npz")
    panel=np.load(PANEL)
    groups=samples(panel["genes"])
    arms=d["condition_id"]; fp=d["action_fp_x"]; dose=config["probe_dose"]
    lookup={name:i for i,name in enumerate(arms)}
    test=sorted(set(arms[d["split"]=="test"]),key=seed)[:12]
    assert not set(test)&set(config["probe"])
    probes=[lookup[k] for k in config["probe"]]; rows=[lookup[k] for k in test]
    results=[]; stored={}; all_timing=[]
    for random_seed in (19,43):
        model,_,stats=load_experiment(DRUG/f"a-{random_seed}-inherit.pt","cuda"); model.eval()
        world=model.world
        assert not bool(world.transition.spatial_effect_enabled)
        pilot=tokens(model,fp[probes+[probes[0]]],[dose,dose,0],"cuda")
        validtok=tokens(model,fp[rows],[dose]*len(rows),"cuda")
        ref=[q[-1:] for q in pilot]
        common=[q[:1] for q in pilot]
        for group,x in groups.items():
            xt=torch.from_numpy(x).cuda()[None]
            obs=torch.ones_like(xt,dtype=torch.bool)
            data=dict(x=stats.transform(xt,obs),observed=obs,valid=obs.any(-1))
            state=world.initial_state(data)
            ps=query(world,state,pilot,cells=True).cpu().numpy()
            features=make_features(state,x,ps)
            supports={k:support_points(v,8) for k,v in features.items()}
            rng=np.random.default_rng(seed(group))
            supports["random"]=(rng.choice(len(x),8,replace=False),np.ones(8)/8)
            for order in (1,2):
                s=state if order==1 else advance(world,state,common,1,24)
                # A new drug is applied after the common first drug. For a continued
                # prefix the measured source is no longer a concurrent vehicle.
                if order==2:
                    def evaluate(s,toks,w=None,cell=False):
                        parts=[]
                        for j in range(0,len(toks[0]),8):
                            aa,rr=[t[j:j+8] for t in toks]; n=len(aa)
                            expanded={k:v.expand(n,*v.shape[1:]) for k,v in s.items()}
                            nxt=world.step(expanded,aa,rr,elapsed_hours=aa.new_full((n,),48.),
                                event=aa.new_full((n,),1,dtype=torch.long),source_kind="pretreatment")
                            z=world.decode(nxt["z"])
                            parts.append(z if cell else z.mean(1) if w is None else (z*w[None,:,None]).sum(1))
                        return torch.cat(parts)
                else:
                    def evaluate(s,toks,w=None,cell=False):
                        return query(world,s,toks,w,cell)
                dense_cells=evaluate(s,validtok,cell=True)
                dense=dense_cells.mean(1)
                base=evaluate(s,ref,cell=True)[0]
                key=f"{random_seed}-{group}-{order}"
                stored[key+"-dense"]=dense.cpu().numpy()
                left,right=np.array(list(combinations(range(len(rows)),2))).T
                for mode,(ids,mass) in supports.items():
                    w=torch.as_tensor(mass,device="cuda",dtype=xt.dtype)
                    subset=restrict(state,ids)
                    if order==2:
                        subset=advance(world,subset,common,1,24)
                        torch.testing.assert_close(subset["z"],s["z"][:,ids],rtol=5e-5,atol=4e-5)
                    y=evaluate(subset,validtok,w)
                    y=y+base.mean(0)-(base[ids]*w[:,None]).sum(0)
                    diff=(y-dense).cpu().numpy()*stats.std
                    stored[key+"-"+mode]=y.cpu().numpy()
                    results.append(dict(group=group,seed=random_seed,order=order,mode=mode,n=len(x),
                        arm=means_rmse(diff),branch=means_rmse(diff[left]-diff[right])))
            if random_seed==19 and len(all_timing)<63:
                registry=sorted(set(arms),key=seed)
                test_rows=np.array([lookup[k] for k in registry])
                for count in (12,64,240):
                    selected=np.resize(test_rows,count)
                    levels=np.where(np.arange(count)<len(test_rows),dose,dose*2)
                    bank=tokens(model,fp[selected],levels,"cuda")
                    def timed(route):
                        z=world.initial_state(data)
                        if route=="dense":
                            return query(world,z,bank).cpu().numpy()
                        pilot_matrix=query(world,z,pilot,cells=True).cpu().numpy()
                        ids,mass=support_points(np.concatenate(pilot_matrix-pilot_matrix.mean(0),axis=1),8)
                        w=xt.new_tensor(mass)
                        base=xt.new_tensor(pilot_matrix[-1])
                        y=query(world,restrict(z,ids),bank,w)
                        return (y+base.mean(0)-(base[ids]*w[:,None]).sum(0)).cpu().numpy()
                    for repeat in range(8):
                        row=dict(group=group,n=count,repeat=repeat)
                        for route in (("dense","sparse") if repeat%2==0 else ("sparse","dense")):
                            t=tick(); out=timed(route); row[route]=tick()-t
                            assert np.isfinite(out).all()
                        if repeat:all_timing.append(row)
    np.savez_compressed("mixseq-predictions.npz",**stored)
    result=dict(groups={k:len(v) for k,v in groups.items()},test=test,probes=config["probe"],
        metrics=results,timing=all_timing)
    Path("mixseq.json").write_text(json.dumps(result,indent=2))
    print("Done",len(groups),len(results),len(all_timing))


if __name__=="__main__":
    main()

