"""Frozen single-drug RNA prediction from each held context's own donor controls."""
import argparse
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

from kaggle import KagglePanel
from paper_panel import ARCHIVE


def predict(panel, name, held, out, weights):
    from native import restore
    model, _, ck = restore(weights/(name+".pt"))
    model.eval()
    in_col, model_col = panel.overlap(ck["genes"])
    state = torch.load(out/(name+"-"+held+".pt"), map_location="cpu", weights_only=True)
    model.transition.load_state_dict(state["transition"])
    read = nn.Linear(model.config.latent, len(state["scale"]), bias=False).cuda()
    read.load_state_dict(state["read"])
    mask = torch.zeros(len(ck["genes"]), device="cuda", dtype=torch.bool)
    mask[model_col] = True
    folds = json.loads((out/"fit.json").read_text())[name+":"+held]
    rep = panel.obs["replicate"]

    def draw(rng, ids):
        return rng.choice(ids, min(96,len(ids)), replace=False)

    @torch.inference_mode()
    def forward(ids):
        x = np.zeros((len(ids), len(mask)), np.float32)
        values = panel.expression[ids][:, in_col]
        x[:, model_col] = np.clip((values-ck["mu"].numpy()[model_col])/ck["sd"].numpy()[model_col], -8, 8)
        x = torch.from_numpy(x).cuda()[None]
        z = model.normalize(model.encoder(x, mask.view(1,1,-1).expand_as(x))[0])
        n = len(panel.drugs)
        pop = dict(z=z.expand(n,-1,-1), valid=torch.ones((n,len(ids)),device="cuda",dtype=torch.bool),
                   context=z.new_zeros(n,model.config.width))
        a = torch.eye(model.config.action_dim,device="cuda")[:n].unsqueeze(1)
        null = torch.zeros_like(a)
        kw = dict(elapsed_hours=z.new_full((n,),24.), event=torch.ones(n,device="cuda",dtype=torch.long),
                  source_kind="contemporaneous_control")
        change = model.state_mean(model.step(pop,a,null,**kw))-model.state_mean(model.step(pop,null,null,**kw))
        extra = ((read(change).cpu()-state["center"]).numpy()*state["scale"].numpy())@state["basis"].numpy()
        return state["common"].numpy()+extra

    # Reproduce the archived pooled query to validate the standalone frozen checkpoint.
    rng = np.random.default_rng(165)
    for cell, donor in folds["fit_groups"]:
        ids = np.flatnonzero((panel.cell==cell)&(rep==donor)&(panel.action=="control"))
        draw(rng, ids)
    all_controls = panel.fold(held)[1]
    pooled = panel.expression[all_controls].mean(0, dtype=np.float64)+forward(draw(rng, all_controls))
    archive = np.load(out/(name+".npz"))
    selected = archive["labels"][:,0] == held
    inspect = [panel.drugs.index(a) for a in archive["labels"][selected,1]]
    pooled_error = float(np.abs(archive["pred"][selected]-pooled[inspect]).max())
    if pooled_error > 1e-5:
        raise ValueError(f"frozen-head reproduction for {held} yielded {pooled_error}")
    groups = {}
    for donor in np.unique(rep[all_controls]):
        ids = all_controls[rep[all_controls] == donor]
        # Identical sampling rule and seed in every donor.
        groups[donor] = forward(draw(np.random.default_rng(165), ids))
    return groups, pooled_error


def evaluate(panel, predictions):
    records = {}
    rep = panel.obs["replicate"]
    for cell, action in panel.labels:
        view = {}
        for donor, pred in predictions[cell].items():
            lookup = (panel.cell == cell)&(rep == donor)
            treated = np.flatnonzero(lookup&(panel.action == action))
            controls = np.flatnonzero(lookup&(panel.action == "control"))
            if len(treated) and len(controls):
                equation = panel.expression[treated].mean(0, dtype=np.float64)-panel.expression[controls].mean(0,dtype=np.float64)
                view[donor] = (pred[panel.drugs.index(action)], equation, min(len(treated),len(controls)))
        for i, j in combinations(sorted(view), 2):
            p, y = view[i][0]-view[j][0], view[i][1]-view[j][1]
            records[(cell,action,i,j)] = (min(view[i][2],view[j][2]), p, y)
    out = {}
    for threshold in (1,16):
        grouped = {}
        by_pair = []
        for (cell, action, i, j), (n, guess, truth) in records.items():
            if n < threshold:
                continue
            zero = np.mean(truth**2)
            own = np.mean((truth-guess)**2)
            swap = np.mean((truth+guess)**2)
            grouped.setdefault((cell,action), []).append((zero, own, swap))
            by_pair.append(dict(cell=cell,drug=action,donors=[i,j],minimum_cells=n,
                                zero_mse=float(zero),own_mse=float(own),swapped_mse=float(swap)))
        means = np.stack([np.mean(x,0) for x in grouped.values()])
        out[str(threshold)] = dict(conditions=len(means), types=len(set(c for c,_ in grouped)),
                                  donor_pairs=len(by_pair), mean_conditional_MSE=dict(zip(("zero","own","swapped"),means.mean(0))),
                                  conditions_own_better_than_zero=int(np.sum(means[:,1]<means[:,0])), pairs=by_pair)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", type=Path, required=True)
    ap.add_argument("--native", type=Path, required=True)
    ap.add_argument("--weights", type=Path, required=True)
    args = ap.parse_args()
    sys.path.insert(0,str(args.native.resolve()))
    p = KagglePanel(Path("."), ARCHIVE.parent/"fusion/schema.npz", Path("verified-symbols.npz"))
    estimates = {}
    for name in ("paired-natural","rna-natural","initial-natural","paired"):
        prediction, error = {}, {}
        for held in p.lines:
            prediction[held],error[held] = predict(p,name,held,args.folder,args.weights)
        np.savez_compressed(args.folder/(name+"-donor-changes.npz"),
                            **{k+"-"+g:v for k,m in prediction.items() for g,v in m.items()})
        estimates[name] = dict(pooled_replay=error, donor=evaluate(p,prediction))
    (args.folder/"donor_contrast.json").write_text(json.dumps(estimates, indent=2, allow_nan=False))
