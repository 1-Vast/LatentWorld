"""Compare where future information is readable along a frozen v4 path."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "checkpoint", "core", "prior", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    sys.path[:0] = [str(args.core), str(args.prior)]
    import native_memory as old
    from src.world.data import Archive
    from src.world.trajectory import load_stepper

    torch.set_num_threads(1)
    torch.manual_seed(19)
    archive = Archive(args.archive, "endpoint")
    model, _, stats = load_stepper(args.checkpoint)
    world = model.world
    model.eval().requires_grad_(False)
    views = {}
    groups = {}
    with torch.no_grad():
        for role in ("train", "val", "test"):
            d = old.part(archive, stats, world, model, role)
            groups[role] = np.array([re.search(r"-(\w{4})_", s).group(1) for s in d["ids"]])
            d["weight"] = old.mass(groups[role])
            end = old.second(world, d, d["s1"])
            d.update(z0=world.state_mean(d["s0"]), z1=world.state_mean(d["s1"]),
                     z2=world.state_mean(end), zmid=world.state_mean(d["obs"]))
            d["raw_plus_z2"] = torch.cat((d["x"], d["z2"]), dim=-1)
            d["raw_reconstruction"] = world.decode(d["s0"]["z"]).mean(dim=1)
            d["ordinary_decode"] = world.decode(end["z"]).mean(dim=1)
            views[role] = d
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        assert not set(groups[a]) & set(groups[b]), (a, b)
    tr, dv, te = (views[k] for k in ("train", "val", "test"))
    y = te["y"]
    predictions, choices, labels = {}, {}, {}

    def evaluate(name, target, rule):
        candidates = [rule(alpha) for alpha in old.PENALTIES]
        scores = [old.rmse(p(dv), dv[target], groups["val"]) for p in candidates]
        j = int(np.argmin(scores))
        predictions[name] = candidates[j](te)
        choices[name] = dict(alpha=old.PENALTIES[j], development=scores)
        labels[name] = target

    def regression(source, target):
        def fit(alpha):
            w = old.ridge(tr[source], tr[target], tr["weight"], alpha)
            return lambda d: old.apply(w, d[source])
        return fit

    for name,key in (("direct_rna","x"), ("direct_encoder","z0"), ("after_step1","z1"),
                     ("after_step2","z2"), ("after_step2_with_rna","raw_plus_z2"),
                     ("observed_middle_rna","ym"), ("observed_middle_latent","zmid"),
                     ("observed_end_latent","ztrue")):
        evaluate(name, "y", regression(key,"y"))
    evaluate("reconstructed_start", "x", regression("z0","x"))

    def two_heads(alpha, recursive):
        first = old.ridge(tr["x"], tr["ym"], tr["weight"], alpha)
        second = old.ridge(tr["ym"] if recursive else tr["x"], tr["y"] - tr["ym"], tr["weight"], alpha)
        def predict(d):
            mid = old.apply(first,d["x"])
            return mid + old.apply(second, mid if recursive else d["x"])
        return predict

    for name, recursive in (("rna_two_steps",True), ("rna_two_labels_direct",False)):
        evaluate(name,"y",lambda a: two_heads(a,recursive))
    predictions.update(common=old.mean(tr["y"],tr["weight"]).expand_as(y),
                       frozen_decoder=te["ordinary_decode"], frozen_start=te["raw_reconstruction"])
    labels.update(common="y", frozen_decoder="y", frozen_start="x")
    values={k:old.rmse(v,te[labels[k]],groups["test"]) for k,v in predictions.items()}
    args.out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.out/"predictions.npz", **{k:v.numpy() for k,v in predictions.items()},
                        truth_end=y.numpy(), truth_start=te["x"].numpy(), donor=groups["test"])
    def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
    summary=dict(inputs={"archive":sha(args.archive),"checkpoint":sha(args.checkpoint),
                         "world_source":sha(args.core/"src/world/model.py"),"prior":sha(args.prior/"native_memory.py")},
                 n={k:len(set(v)) for k,v in groups.items()}, options=choices, targets=labels,
                 rmse=values, held=groups["test"].tolist())
    (args.out/"scores.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    print(values)


if __name__ == "__main__":
    main()
