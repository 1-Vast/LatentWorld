"""Independently score all A673 policy rows and cross-check the companion reports."""
import json
from pathlib import Path

import numpy as np


def read(file):
    return json.loads(file.read_text())


def main():
    root = Path(__file__).resolve().parent
    rows = read(root/"switch-readout.json")
    upstream = Path("/root/autodl-tmp/lcw_switch50_20261203.eNV2CA/math50")
    published = read(Path("/root/autodl-tmp/lcw_stage2_amplitude50_20261204/results.json"))["panels"]["Ewing_pair"]
    error = []
    direct_fallback = {}
    basis = Path("/root/autodl-tmp/lcw_stage2_amplitude50_20261204/out/Ewing_pair.npz")
    direct = np.load(basis)
    with np.load(root/"switch-readout-arrays.npz") as arrays:
        for key in ("forecast/mse","forecast/spo","measured/mse","measured/spo"):
            primary = rows["summary"][key]
            sub = [r for r in rows["rows"] if r["lane"]+"/"+r["mode"]==key]
            adjusted, choices, changed = [], [], []
            for fold in range(6):
                match = [r for r in sub if r["fold"]==fold]
                for j,r in enumerate(match):
                    b,p,y = arrays[f"{fold}/{j}/{key}"]
                    regret = lambda x: y.max() - y[np.abs(x.max()-x)<=1e-10].mean()
                    support = list(r["calibration_proposals"].values())
                    approved = r["stable"] and support and np.mean(support)>0
                    for kind,v in (("common",b),("readout",p),("combined",p if approved else b)):
                        error.append(abs(regret(v) - r[kind]))
                    baseline = direct[f"{fold}/{j}/forecast/mse/direct"]
                    chosen = p if approved else baseline
                    adjusted.append(regret(chosen))
                    choices.append(regret(baseline))
                    changed.append(int(chosen.argmax() != baseline.argmax()))
            error.append(abs(primary["readout"]-published["metrics"][key+"/gate"]["regret"]))
            direct_fallback[key] = dict(regret=float(np.mean(adjusted)), baseline=float(np.mean(choices)),
                                        changes=int(np.sum(changed)))
    assert len(rows["rows"])==144 and max(error)<1e-8
    near=read(upstream/"near.json")
    verification=read(upstream/"verification-full.json")
    out={"scalars_rechecked":len(error),"max_difference":float(max(error)),
         "unique_menus":len({(r["origin"],r["stage"]) for r in rows["rows"]}),
         "direct_as_fallback_exploratory":direct_fallback,
         "switch50_controlled_records":verification["held_source_policy_rows"],
         "switch50_max_regret_difference":verification["maximum_regret_diff"],
         "switch50_last_layer_examples":near}
    (root/"switch-verification.json").write_text(json.dumps(out,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
