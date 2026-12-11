"""On the experiment server, replace held-out future values and rerun all model arms."""
import json
import tempfile
from pathlib import Path

import numpy as np

import run


def main():
    original = run.HERE
    out = {}
    with tempfile.TemporaryDirectory(dir=original) as temporary:
        tmp = Path(temporary)
        run.HERE = tmp
        rng = np.random.default_rng(27183)
        for panel in ["cuomo","jerber","sctie"]:
            for filename in ([panel,"motif"] if panel=="sctie" else [panel]):
                with np.load(original/f"{filename}.npz") as archive:
                    data = dict(archive)
                if panel == "sctie":
                    with np.load(original/"sctie.npz") as source:
                        future = np.char.startswith(source["group"],"6-")
                    for key in (["x","a"] if filename=="sctie" else ["a"]):
                        data[key][future] = rng.normal(2.,1.,data[key][future].shape)
                else:
                    held = data["split"]=="test" if panel=="cuomo" else data["unit"]=="pool1"
                    block = data["mean"][held,1:].copy()
                    # Preserve missingness so the original eligibility decision stays identical.
                    valid = np.isfinite(block)
                    block[valid] = rng.normal(2.,1.,valid.sum())
                    data["mean"][held,1:] = block
                np.savez(tmp/f"{filename}.npz",**data)
            run.sctie() if panel=="sctie" else run.human(panel)
            dest = f"{panel}_predictions.npz"
            with np.load(original/dest) as orig, np.load(tmp/dest) as changed:
                assert set(orig.files)==set(changed.files)
                assert np.max(np.abs(orig["truth"]-changed["truth"])) > .1
                models = [k for k in orig.files if k not in {"ids","truth"}]
                maximum = max(float(np.abs(orig[k]-changed[k]).max()) for k in models)
                assert maximum < 1e-12
                out[panel] = {"prediction_arrays":len(models),"max_prediction_change":maximum}
    run.HERE = original
    (original/"isolation.json").write_text(json.dumps(out,indent=2))
    print(out)


if __name__=="__main__":
    main()
