"""Release replay of measured A375 branches and held-out sci-Plex A549 trajectories."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(code, archives, out, device):
    sys.path.insert(0, str(code))
    from src.world.training import load_experiment

    study = archives / "lcw_stage2_drug30_20261203.yqwShz"
    project = archives / "lcw_time_core_ba8d2e46/project/research"
    drug = project / "2026-12-02-core-integration/drug"
    panel = project / "2026-12-02-staged-world/drug/panel.npz"
    ckpt = study / "weights/C-inherit-19.pt"
    inputs = np.load(panel)
    assert np.array_equal(inputs["genes"], np.load(drug / "chains.npz")["feature_names"])
    x = torch.from_numpy(np.log1p(np.expm1(inputs["geo"]) / 100).astype("f4")).to(device)
    fp = torch.as_tensor(inputs["geo_fp"], dtype=torch.float32, device=device)
    model, _, stats = load_experiment(ckpt, device)
    model.eval()
    torch.set_num_threads(1)

    def state(cloud):
        cloud = cloud.unsqueeze(1)
        valid = torch.ones_like(cloud, dtype=torch.bool)
        return model.world.initial_state(dict(x=stats.transform(cloud,valid), observed=valid, valid=valid.any(-1)))

    def tokens(descriptors, levels):
        active = levels > 0
        condition = dict(features={"fp":descriptors}, masks={"fp":active[:,None].expand_as(descriptors)},
                         intensity=levels, active=active)
        return model.action(condition), model.reference(condition)

    row = torch.tensor([0,0,1,1],device=device)
    switch = torch.tensor([0,1,0,1],device=device)
    first = tokens(fp[:1].expand(4,-1), torch.full((4,), 2.,device=device))
    second = tokens(fp[1]*switch[:,None], 10.*switch)
    hours = torch.full((4,),72.,device=device)
    event = [torch.ones_like(row), torch.where(switch==1,1,3)]
    with torch.no_grad():
        initial = state(x[row,0])
        predicted = model.world.rollout(initial, [first[0], second[0]], [first[1], second[1]],
                                        elapsed_hours=[hours,hours], events=event,
                                        source_kind="contemporaneous_control")
        z1, z2 = predicted
        assert torch.allclose(z1["z"][::2], z1["z"][1::2], atol=1e-6)
        replay = model.world.step(z1,*second,elapsed_hours=hours,event=event[1],source_kind="pretreatment")
        torch.testing.assert_close(replay["z"],z2["z"])
        read = lambda z: stats.inverse(model.world.decode(z["z"])).mean(1)
        a375 = read(z2).cpu().numpy()
        observed = x[row,2+switch].cpu().numpy()
        skip = model.world.step(initial,*second,elapsed_hours=hours,event=event[1],source_kind="pretreatment")
        restart = model.world.step(state(x[row,1]),*second,elapsed_hours=hours,event=event[1],source_kind="pretreatment")
        alternatives = {"open":a375,"skip":read(skip).cpu().numpy(),"restart":read(restart).cpu().numpy()}
    difference = lambda v:v[1::2]-v[::2]
    lag = {k:float(np.sqrt(np.mean((difference(v)-difference(observed))**2))) for k,v in alternatives.items()}
    assert np.isfinite(a375).all() and np.max(abs(difference(a375))) > 0
    hist = study / "predictions/features-E-inherit-19-open.npz"
    difference_to_history = float(np.max(abs(a375-np.load(hist)["absolute"])))
    assert difference_to_history < 2e-5, difference_to_history
    np.savez_compressed(out/"a375-forecast.npz", observed=observed, **alternatives)
    chain, fitted = drug/"chains.npz", drug/"b-19-inherit.pt"
    call=[sys.executable, str(code/"main.py"), "evaluate-rollout","--checkpoint",str(fitted),"--data",str(chain),
          "--out",str(out/"a549-full.json"),"--device",device,"--seed","19","--cap","64","--split","test"]
    with (out/"a549.log").open("w") as log:
        subprocess.run(call, check=True, stdout=log, stderr=subprocess.STDOUT)
    result=json.loads((out/"a549-full.json").read_text())
    assert set(result["horizons"]) == {"1","2"}
    archive=np.load(chain)
    sel=archive["split"]=="test"
    outdata={"runtime":{"torch":torch.__version__,"device":device},
             "a375":{"studies":["GSE306207"],"matched_groups":2,"branches":["withdraw","switch"],
             "rna_genes":observed.shape[-1],"step_hours":[72,72],"historical_max_abs_delta":difference_to_history,
             "switch_withdraw_observed_difference_rmse":lag,
             "zero_difference_rmse":float(np.sqrt(np.mean(difference(observed)**2))),
             "rollout_step_replay_max_delta":float((replay["z"]-z2["z"]).abs().max())},
             "a549":{"source_kind":str(archive["source_kind"]),"test_paths":len(set(archive["trajectory_id"][sel])),
             "test_drugs":len(set(archive["condition_id"][sel])),"step_hours":[24,48],"horizons":list(result["horizons"]),
             "open_group_macro_rmse":{h:v["scores"]["open"]["group_macro_rmse"] for h,v in result["horizons"].items()}},
             "artifacts_sha256":{str(p.relative_to(archives)):digest(p) for p in [ckpt,panel,hist,chain,fitted]}}
    (out/"world.json").write_text(json.dumps(outdata,indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code",required=True,type=Path)
    parser.add_argument("--archives",default="/root/autodl-tmp",type=Path)
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--device",default="cpu")
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    main(args.code.resolve(),args.archives.resolve(),args.out.resolve(),args.device)
