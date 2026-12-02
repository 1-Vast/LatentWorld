"""Export a compact inference bundle and replay all 22 Cuomo windows from the source panel."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from forecast import forecast


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            value.update(block)
    return value.hexdigest()


def export(fold, panel_path, bundle):
    bundle.mkdir(parents=True, exist_ok=True)
    freeze = json.loads((fold/"freeze.json").read_bytes())
    with np.load(fold/"base.npz", allow_pickle=False) as b:
        config = json.loads(str(b["config"]))
        # This independent inference implementation supports the actual released encoder.
        if config["phase"] or config["decode_gain"] or b["basis"].shape != (64,15):
            raise ValueError("Frozen encoder differs from the supported Cuomo release")
        weights = {k:b[k] for k in ("reference","basis","genes","clock_reference",
                                      "clock_metric","clock_scale","temperature","times")}
        np.testing.assert_array_equal(weights["times"], [0,24,48,72])
        np.testing.assert_array_equal(weights["genes"], freeze["features"])
        weights.update(tail=config["tail"], radius=config["radius"])
    for head in ("open","direct"):
        with np.load(fold/(head+".npz"), allow_pickle=False) as m:
            weights.update({head+"_"+k:m[k] for k in ("map1","map2","bend1","bend2","scale")})
    np.savez_compressed(bundle/"weights.npz", **weights)
    genes = weights["genes"]
    with np.load(panel_path, allow_pickle=False) as raw:
        row_ids = raw["ids"].tolist()
        allgenes = raw["genes"].tolist()
        cols = [allgenes.index(g) for g in genes]
        selected = np.isin(row_ids, freeze["roles"]["test"])
        raw64 = raw["x"][selected][:,:,cols].astype(float)
        present = np.isfinite(raw64).all(-1)
        row, stage = np.where(present[:,:-2] & present[:,1:-1] & present[:,2:])
        ids = np.asarray(row_ids)[selected][row]
        physical = raw["culture_ids"][selected][row]
        source = raw64[row,stage]
        source = (source-source.mean(1,keepdims=True))/np.maximum(source.std(1,keepdims=True),1e-8)
    if len(source) != 22 or set(physical) != {"expt_21","expt_34","expt_37"}:
        raise ValueError("Reconstructed windows differ from the three-culture Cuomo release")
    sample = min(range(len(ids)), key=lambda k:(str(ids[k]),int(stage[k])))
    np.savez_compressed(bundle/"example.npz", source=source[sample:sample+1], genes=genes)
    max_diff, expected = {}, {}
    with np.load(fold/"results.npz", allow_pickle=False) as observed, np.load(bundle/"weights.npz",allow_pickle=False) as model:
        np.testing.assert_array_equal(ids, observed["ids"])
        np.testing.assert_array_equal(stage, observed["stage"])
        np.testing.assert_array_equal(physical, observed["groups"])
        np.testing.assert_array_equal(genes, observed["genes"])
        np.testing.assert_allclose(source, observed["x0"], atol=1e-10, rtol=0)
        for route in ("open", "direct", "same_direct"):
            pred = forecast(model,source,genes,route)
            err = np.abs(pred["prediction"][:,-1]-observed[route])
            pdiff = np.abs(pred["origin_probability"]-observed["p"])
            np.testing.assert_allclose(err,0,atol=1e-9,rtol=0)
            np.testing.assert_allclose(pdiff,0,atol=1e-9,rtol=0)
            max_diff[route] = float(err.max())
            max_diff["posterior"] = float(pdiff.max())
            with np.load(bundle/"example.npz",allow_pickle=False) as example:
                single = forecast(model,example["source"],example["genes"],route)
            np.testing.assert_allclose(single["prediction"],pred["prediction"][sample:sample+1],atol=1e-9,rtol=0)
            expected[route] = single["prediction"]
            expected["origin_probability"] = observed["p"][sample:sample+1]
            expected[route+"_archive_48h"] = observed[route][sample:sample+1]
    np.savez_compressed(bundle/"expected.npz", **expected)
    record = dict(windows=len(ids), cultures=sorted(set(physical)), comparison_atol=1e-9,
                  origin_rows_per_stage={str(i):int((stage==i).sum()) for i in np.unique(stage)},
                  selected_example=dict(trajectory=str(ids[sample]), origin_hours=int(24*stage[sample])),
                  max_absolute_difference=max_diff, input_fields=["source","genes"],
                  input_sha256={p.name:digest(p) for p in [panel_path,fold/"base.npz",fold/"direct.npz",
                      fold/"open.npz",fold/"freeze.json",fold/"results.npz"]},
                  bundle_sha256={n:digest(bundle/n) for n in ("weights.npz","example.npz","expected.npz")})
    (bundle/"replay.json").write_text(json.dumps(record,indent=2)+"\n",encoding="utf8")
    print(json.dumps(record,indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("fold","panel","bundle"):
        ap.add_argument("--"+key,type=Path,required=True)
    args = ap.parse_args()
    export(args.fold,args.panel,args.bundle)
