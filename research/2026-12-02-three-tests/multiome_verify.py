"""Audit every scored forecast against disjoint source barcodes and donor-day RNA."""
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def main():
    panel = np.load(ROOT / "multiome.npz")
    predictions = np.load(ROOT / "multiome-pred.npz")
    scores = json.loads((ROOT / "multiome-test.json").read_bytes())
    records = json.loads((ROOT / "multiome-source.json").read_bytes())
    genes = panel["gene"]
    endpoints = {}
    checks = []
    for n, donor in enumerate(panel["donor"]):
        for j, day in enumerate(panel["days"]):
            path = ROOT / "multiome-source" / f"{donor}-{day}.npz"
            rec = next(r for r in records if r["donor"] == donor and r["day"] == day)
            assert hashlib.sha256(path.read_bytes()).hexdigest() == rec["sha256"]
            with np.load(path) as raw:
                xids, aids = set(raw["rbar"]), set(raw["abar"])
                assert len(xids) == len(aids) == 96 and xids.isdisjoint(aids)
                lookup = dict(zip(raw["gene"], range(len(raw["gene"]))))
                x = raw["x"][:, [lookup[g] for g in genes]]
                np.testing.assert_array_equal(x, panel["x"][n, j])
                np.testing.assert_array_equal(raw["a"], panel["a"][n, j])
                endpoints[n, j] = x.astype(float).mean(axis=0)
    summaries = {}
    for tag, result in scores.items():
        i, j = map(int,tag)
        source = panel["x"][:, i].mean(1)
        near = min(itertools.combinations(range(4), 2), key=lambda ij: np.linalg.norm(source[ij[0]]-source[ij[1]]))
        assert list(near) == result["nearest"]
        for label, test, metrics in [(str(d), [d], result["loo"][d]) for d in range(4)] + [("pair", list(near), result["pair"])]:
            head = f"{tag}_{label}_"
            cols = predictions[head+"sel"]
            assert len(np.unique(cols)) == 128
            obs = np.stack([endpoints[d,j][cols] for d in test])
            np.testing.assert_allclose(obs,predictions[head+"truth"],atol=1e-12,rtol=0)
            for arm, stored in metrics.items():
                errors = predictions[head+"p_"+arm] - obs
                if label == "pair": errors = errors[0] - errors[1]
                checks.append(abs(float(np.sqrt(np.mean(errors**2))) - stored))
        rows=result["loo"]
        means={k:float(np.mean([row[k] for row in rows])) for k in rows[0]}
        wrong=[np.mean([row[f"wrong{k}"] for k in (1,2,3)]) for row in rows]
        summaries[tag]=dict(loo=means,wrong_atac=float(np.mean(wrong)),
            atac_beats_composition=sum(row["atac"]<row["composition"] for row in rows),
            atac_beats_wrong=int(sum(row["atac"]<w for row,w in zip(rows,wrong))),
            pair=result["pair"],pair_wrong=float(np.mean([result["pair"][f"wrong{k}"] for k in (1,2,3)])),
            pair_donors=panel["donor"][list(near)].tolist(),zero_difference=result["zero_diff"])
    assert max(checks) < 1e-10
    out=dict(source_samples=len(records),disjoint_rna_nuclei=96*len(records),disjoint_atac_nuclei=96*len(records),
             gene_count=len(genes),score_checks=len(checks),max_score_error=max(checks),horizons=summaries)
    (ROOT/"multiome-verification.json").write_text(json.dumps(out,indent=2))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
