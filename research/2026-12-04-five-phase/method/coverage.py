"""Matched test of training coverage and training horizon after the CLI smoke study."""
import json
from pathlib import Path

import numpy as np
import torch

from branch_world import build_world
from src.world.config import WorldConfig
from train_panel import Panel, forward_panel


def main():
    path=Path("coverage")
    path.mkdir(exist_ok=True)
    config=WorldConfig(**json.loads(Path("config.json").read_text()))
    rows={}
    for f in range(5):
        panel=Path(f"artifacts/fold{f}.npz")
        test=Panel(panel,"test","cuda",labels=True)
        for keep_singles in (False,True):
            train=Panel(panel,"train","cuda",labels=True)
            if not keep_singles:
                measured=train.y.isfinite().any(-1)
                train.y=train.y.masked_fill(~measured.all(2,keepdim=True)[...,None],float("nan"))
            mean,scale=train.source_scale()
            for weight in (0.,.5):
                torch.manual_seed(71)
                world=build_world(config).cuda()
                opt=torch.optim.AdamW(world.parameters(),lr=.001)
                for step in range(1,101):
                    opt.zero_grad(set_to_none=True)
                    _,loss,_=forward_panel(world,train,mean,scale,"paths")
                    (loss["state"]+weight*(loss["branch"]+loss["interaction"])).backward()
                    torch.nn.utils.clip_grad_norm_(world.parameters(),2.)
                    opt.step()
                    if step not in (24,100):
                        continue
                    with torch.no_grad():
                        world.eval()
                        pred,_,_ = forward_panel(world,test,mean,scale,"paths")
                        world.train()
                    y=test.y.cpu().numpy()
                    pred=pred.cpu().numpy()
                    complete=np.isfinite(y[:,1]).all((1,2))
                    d=pred[:,1,0]-pred[:,1,1]-(y[:,1,0]-y[:,1,1])
                    per=np.sqrt(np.mean(d[complete].astype(np.float64)**2,axis=1))
                    mode=f"{'single_and_paired' if keep_singles else 'paired_only'}/{weight}/{step}"
                    rows.setdefault(mode,[]).extend(per.tolist())
                    name=f"{f}-{keep_singles}-{weight}-{step}"
                    torch.save(world.state_dict(),path/(name+".pt"))
                    np.savez_compressed(path/(name+".npz"),prediction=pred,clone=test.ids)
                    if keep_singles and step==24:
                        label="0" if not weight else "0.5"
                        with np.load(f"artifacts/{f}-native-{label}.npz") as cli:
                            np.testing.assert_array_equal(cli["prediction"],pred)
    rng=np.random.default_rng(407)
    scores={k:float(np.mean(v)) for k,v in rows.items()}
    paired={}
    for coverage in ["single_and_paired","paired_only"]:
        for step in (24,100):
            key=f"{coverage}/{step}"
            dif=np.array(rows[f"{coverage}/0.5/{step}"])-rows[f"{coverage}/0.0/{step}"]
            indices=rng.integers(len(dif),size=(5000,len(dif)))
            paired[key]=dict(difference=float(dif.mean()),wins=int((dif<0).sum()),
                            descriptive_ci=np.quantile(dif[indices].mean(1),[.025,.975]).tolist())
    Path("coverage.json").write_text(json.dumps({"d6":scores,"paired":paired,"n":44,
                      "step24_cli_equal":True},indent=2)+"\n")
    print(json.dumps(scores))


if __name__=="__main__":
    main()
