"""Independent replay, source label, and scoring checks for the forecast queue."""
import json
from pathlib import Path
import numpy as np


root = Path(__file__).resolve().parent
data = Path("/root/autodl-tmp/lcw_horizon10_20261203/source")
primary, replay = root/"primary", root/"replay"
reference = json.loads((primary/"summary.json").read_text())
assert reference == json.loads((replay/"summary.json").read_text())
counts = dict(repeat_arrays=0, raw_labels=0, source_scores=0, fit_matrices=0,
              repeated_npz=0, scores_max_abs=0., labels_max_abs=0.)
proofs = {}
for p in sorted(primary.glob("*.npz")):
    other = replay/p.name
    with np.load(p) as a, np.load(other) as b:
        assert a.files == b.files
        for k in a.files:
            assert np.array_equal(a[k], b[k]), (p.name, k)
            counts["repeat_arrays"] += 1
        counts["repeated_npz"] += 1

for panel, panel_metrics in reference.items():
    src = np.load(data/f"{panel}.npz", allow_pickle=True)
    group_ix = {str(g): i for i, g in enumerate(src["groups"])}
    gene_ix = {str(g): i for i, g in enumerate(src["genes"])}
    proofs[panel] = {}
    for hstr, methods in panel_metrics.items():
        horizon = int(hstr)//24
        differences = []
        for p in sorted(primary.glob(f"{panel}-*-{horizon}.npz")):
            i = p.name.split("-")[1]
            with np.load(primary/f"{panel}-{i}-fit.npz") as fit, np.load(p) as pred:
                ids = set(pred["ids"])
                assert set(fit["train"]).isdisjoint(ids)
                assert set(fit["train"]).union(ids) == set(group_ix)
                select = [gene_ix[str(g)] for g in fit["genes"]]
                eig = np.linalg.eigvalsh(fit["candidate"])
                assert eig.min() >= -1e-10 and eig.max() <= 1+1e-10
                np.testing.assert_allclose(eig, np.linalg.eigvalsh(fit["permuted"]), atol=1e-10)
                assert np.all(np.zeros((1, len(eig)))@fit["candidate"] == 0)
                counts["fit_matrices"] += 1
                truth = np.stack([src["x"][group_ix[uid], phase+horizon, select]
                                  for uid, phase in zip(pred["ids"], pred["phase"])])
                np.testing.assert_array_equal(truth, pred["truth"])
                counts["raw_labels"] += truth.size
                for uid in ids:
                    chosen = pred["ids"] == uid
                    for m, metrics in methods.items():
                        mse = np.linalg.norm(pred[m][chosen]-truth[chosen])**2/truth[chosen].size
                        diff = abs(mse-metrics["source_mse"][uid])
                        counts["scores_max_abs"] = max(counts["scores_max_abs"], diff)
                        counts["source_scores"] += 1
                differences.extend(np.max(np.abs(pred["candidate"]-pred["terminal_only"]),axis=1))
        proofs[panel][hstr] = {"windows": len(differences),
                              "changed_by_consuming_midpoint": sum(float(d)>1e-12 for d in differences),
                              "max_abs_consumption_effect": float(max(differences))}
        if horizon == 2:
            assert max(differences) == 0
assert counts["scores_max_abs"] < 1e-10
report = {"replay": counts, "state_consumption": proofs}
(root/"verification.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report))
