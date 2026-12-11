"""Post-fit decomposition of single-action response. No new fit or threshold."""
import argparse
import json
from pathlib import Path

import numpy as np

from kaggle import KagglePanel
from paper_panel import ARCHIVE, score


def compare(panel, folder):
    treated, origins, donor_mean, trained_response = [], [], [], []
    for target_type, action in panel.labels:
        start = panel.expression[(panel.cell == target_type) & (panel.action == "control")].mean(0, dtype=np.float64)
        end = panel.expression[(panel.cell == target_type) & (panel.action == action)].mean(0, dtype=np.float64)
        raw, delta = [], []
        for celltype in panel.lines:
            if celltype == target_type:
                continue
            type_end, type_delta = [], []
            for donor in np.unique(panel.obs["replicate"]):
                group = (panel.cell == celltype) & (panel.obs["replicate"] == donor)
                treated_id = group & (panel.action == action)
                vehicle_id = group & (panel.action == "control")
                if treated_id.any() and vehicle_id.any():
                    x = panel.expression[vehicle_id].mean(0, dtype=np.float64)
                    y = panel.expression[treated_id].mean(0, dtype=np.float64)
                    type_end.append(y)
                    type_delta.append(y-x)
            if type_end:
                raw.append(np.mean(type_end, 0))
                delta.append(np.mean(type_delta, 0))
        origins.append(start)
        treated.append(end)
        donor_mean.append(np.mean(raw, 0))
        trained_response.append(start+np.mean(delta, 0))
    src, obs, raw, common = map(np.stack, (origins, treated, donor_mean, trained_response))
    np.testing.assert_allclose(common, np.load(folder/"common.npz")["pred"], atol=1e-10, rtol=0)
    packet = {}
    for label, cols in (("5000", np.arange(obs.shape[1])), ("verified", panel.validated)):
        summary = {k: score(v, obs, src, cols, panel.labels) for k,v in (("other_types_absolute",raw),("anchored",common))}
        by_model = {}
        for tag in ("paired-natural", "rna-natural", "initial-natural", "paired"):
            est = np.load(folder/(tag+".npz"))["pred"]
            correction = (est-common)[:,cols]
            residual = (obs-common)[:,cols]
            def describe(selected):
                r, u = residual[selected].flatten(), correction[selected].flatten()
                rr, uu, ru = np.dot(r,r), np.dot(u,u), np.dot(r,u)
                # The exact change in mean squared error for adding the learned correction.
                parts = dict(correction_energy=float(uu/len(r)), alignment_credit=float(2*ru/len(r)),
                             mse_change=float((uu-2*ru)/len(r)), cosine=float(ru/np.sqrt(uu*rr)))
                actual = np.mean(np.square(r-u))-np.mean(np.square(r))
                assert abs(parts["mse_change"]-actual) < 1e-12
                return parts
            by_model[tag] = {"all_conditions":describe(slice(None)), "by_type":{
                cell:describe(panel.labels[:,0] == cell) for cell in panel.lines}}
        packet[label] = {"frozen_reference":summary, "correction_vs_common":by_model}
    return packet


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", type=Path, required=True)
    args = ap.parse_args()
    panel = KagglePanel(Path("."), ARCHIVE.parent/"fusion/schema.npz", Path("verified-symbols.npz"))
    results = compare(panel, args.folder)
    (args.folder/"anchor_diagnostic.json").write_text(json.dumps(results, indent=2, allow_nan=False))
