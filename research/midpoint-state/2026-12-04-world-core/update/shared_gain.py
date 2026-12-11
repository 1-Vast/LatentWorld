"""Separate development-only scalar selection and application on reference panels."""
import argparse
import json
from pathlib import Path

import numpy as np
from experiment import DATA, PANELS, Forecaster, origin_rows, rollout


root = Path(__file__).resolve().parent
primary = root/"primary"
frozen = root/"gain-frozen.json"
dev = ("strober", "tcell")


def fit():
    # Each panel and horizon has unit weight on the scale of its direct MSE.
    # All donors have identical numbers of windows within a panel/horizon.
    num, denom = 0., 0.
    for name in dev:
        for h in (2, 3):
            stats = np.zeros(3)
            for p in sorted(primary.glob(f"{name}-*-{h}.npz")):
                with np.load(p) as a:
                    d = a["ordinary_recursive"]-a["direct"]
                    r = a["truth"]-a["direct"]
                    stats += [np.sum(d*r), np.sum(d*d), np.sum(r*r)]
            num += stats[0]/stats[2]
            denom += stats[1]/stats[2]
    gain = float(np.clip(num/denom, 0, 1))
    frozen.write_text(json.dumps({"gain": gain, "development": list(dev),
        "objective": "source-equal direct-normalized MSE, equal horizon/panel",
        "use": "one-shot direct-to-recursive interpolation; apply same gain to recursive rewrites"}, indent=2))


def apply():
    gain = json.loads(frozen.read_text())["gain"]
    output = {}
    for name in PANELS:
        raw = np.load(DATA/f"{name}.npz", allow_pickle=True)
        groups = {str(v): i for i, v in enumerate(raw["groups"])}
        genes = {str(v): i for i, v in enumerate(raw["genes"])}
        output[name] = {}
        for h in (2, 3):
            by_method = {}
            for p in sorted(primary.glob(f"{name}-*-{h}.npz")):
                fold = p.name.split("-")[1]
                with np.load(primary/f"{name}-{fold}-fit.npz") as f, np.load(p) as a:
                    train_ids = [groups[x] for x in f["train"]]
                    features = [genes[x] for x in f["genes"]]
                    test_ids = list(dict.fromkeys(a["ids"]))
                    test_ix = [groups[x] for x in test_ids]
                    x = raw["x"][train_ids][:, :, features].astype("float64")
                    q = raw["x"][test_ix][:, :, features].astype("float64")
                    configs = {int(k): v for k,v in json.loads(str(f["configs"])).items()}
                    base = Forecaster(x, configs)
                    source, phase = origin_rows(q, h)
                    preds = {"direct": a["direct"], "ordinary_recursive": a["ordinary_recursive"],
                        "oof_scalar": a["scalar"], "single_mix": a["direct"]+gain*(a["ordinary_recursive"]-a["direct"])}
                    np.testing.assert_array_equal(preds["direct"], base.predict(source, phase, h))
                    for mode in ("candidate", "terminal_only"):
                        preds[mode] = rollout(base, source, phase, h, len(test_ids), mode,
                                             {"candidate":gain*np.eye(len(features))})
                    np.savez_compressed(root/f"gain-{name}-{fold}-{h}.npz", **preds)
                    for m,pred in preds.items():
                        by_method.setdefault(m, {}).update({uid: float(np.mean((pred[a["ids"]==uid]-
                            a["truth"][a["ids"]==uid])**2)) for uid in test_ids})
            output[name][24*h] = {m: {"rmse": float(np.sqrt(np.mean(list(vals.values())))),
                "wins_v_direct":sum(v < by_method["direct"][uid] for uid,v in vals.items()), "n":len(vals)}
                for m,vals in by_method.items()}
    (root/"gain-summary.json").write_text(json.dumps(output, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("fit", "apply"))
    args = ap.parse_args()
    fit() if args.mode == "fit" else apply()
