"""Distance to measured-restart predictions, scored with the same frozen continuation."""
import argparse
import json
from pathlib import Path

import numpy as np


def scoring(values, reference, groups, mask):
    per_window = np.sqrt(np.square(values[:,mask] - reference[:,mask]).mean(axis=(1,2)))
    return np.mean([per_window[groups == group].mean() for group in set(groups)])


def main(out):
    metrics = {}
    base = np.load(out / "frozen.npz", allow_pickle=False)
    for name in ("frozen","midpoint_101","midpoint_202","teacher_101","teacher_202","future_101","future_202"):
        metrics[name] = {}
        with np.load(out / (name+".npz")) as f:
            for key in (k for k in f.files if k.endswith("/truth")):
                panel = key[:-6]
                pred = f[panel+"/frozen/own"]
                teacher = f[panel+"/frozen/measured"]
                np.testing.assert_array_equal(teacher, base[panel+"/frozen/measured"])
                truth, groups = f[key], f[panel+"/group"]
                res = {}
                for lab, mask in (("tuned",slice(None,None,2)),("reserved",slice(1,None,2))):
                    res[lab] = {stat:float(scoring(a,b,groups,mask)) for stat,a,b in
                            (("signature_gap",pred,teacher),("real_error",pred,truth),("measured_real_error",teacher,truth))}
                metrics[name][panel] = res
    base.close()
    (out / "task_gap.json").write_text(json.dumps(metrics,indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    main(p.parse_args().out)
