"""Compare the same frozen forecasts to new cells from the original plate."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq

from verify import pearson


def main(run):
    folder = Path(run)
    meta = json.loads(Path("panel-meta.json").read_text())
    labels = json.loads(Path("rescore/labels-5-10.json").read_text())
    lines = meta["test_lines"]
    actions = meta["actions"]
    genes = meta["gene_axis"]
    init = np.load("expression.npz")
    old = set(init["barcode"].tolist())
    seen = set()
    G = pq.read_table("g2.pq").to_pandas().set_index("ensembl_id").token_id.to_dict()
    tokens = np.array([G[i] for i in genes])
    tokmap = {t: i for i, t in enumerate(tokens)}
    sums = np.zeros((len(lines), len(actions) + 1, len(genes)), np.float64)
    n = np.zeros(sums.shape[:2], int)
    for source in sorted(Path("rescore").glob("*.pq")):
        table = pq.read_table(source)
        ix = lines.index
        ia = (["control"] + actions).index
        for v in table.to_pylist():
            assert v["plate"] == "plate4"
            barcode = v["BARCODE_SUB_LIB_ID"]
            if barcode in old or barcode in seen:
                continue
            l, a = ix(v["cell_line_id"]), ia(labels[v["sample"]])
            seen.add(barcode)
            counts = v["expressions"][1:]
            scale = 10000 / sum(counts)
            for t, c in zip(v["genes"][1:], counts):
                if t in tokmap:
                    sums[l, a, tokmap[t]] += np.log1p(c * scale)
            n[l, a] += 1
    end = np.divide(sums, n[..., None], out=np.zeros_like(sums), where=n[..., None] > 0)
    available = (n[:, :1] >= 16) & (n[:, 1:] >= 16)
    target = end[:, 1:]
    change = target - end[:, :1]
    base = np.load(folder / "base.npz")
    pred = {k: base[k] for k in base.files if k not in ("source", "truth")}
    pred.update(
        {f.stem: np.load(f)["prediction"] for f in folder.glob("*-natural.npz")}
    )
    scores = {}

    def metric(values):
        return [
            float(row[ok].mean())
            if (ok.any() and np.all(np.isfinite(row[ok])))
            else None
            for row, ok in zip(values, available)
        ]

    def means(vals):
        return (
            float(np.mean([v for v in vals if v is not None]))
            if any(v is not None for v in vals)
            else None
        )

    for key, v in pred.items():
        delta = v - base["source"][:, None]
        rho = metric(pearson(delta, change))
        shared_ref = metric(pearson(delta, target - base["source"][:, None]))
        e = metric(((v - target) ** 2).mean(-1))
        d = metric(((delta - change) ** 2).mean(-1))
        er = [x**0.5 if x is not None else None for x in e]
        dr = [x**0.5 if x is not None else None for x in d]
        scores[key] = dict(
            endpoint_rmse=means(er),
            delta_rmse=means(dr),
            delta_pcc=means(rho),
            same_new_treatment_pcc_with_original_control=means(shared_ref),
            endpoint_rmse_by_line=er,
            delta_rmse_by_line=dr,
            delta_pcc_by_line=rho,
        )
    predictions = [folder / "base.npz", *sorted(folder.glob("*-natural.npz"))]
    truth_repeat = metric(pearson(base["truth"] - base["source"][:, None], change))
    record = dict(
        held_lines=lines,
        actions=actions,
        new_cells=int(n.sum()),
        new_counts=n.tolist(),
        overlap_with_original=len(seen & old),
        targets_passing=int(available.sum()),
        complete=bool(available.all()),
        original_vs_new_measured_delta_pcc_by_line=truth_repeat,
        weights_and_predictions="same fitted prediction arrays as before the independent endpoint download",
        pred_files={
            f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in predictions
        },
        scores=scores,
    )
    (folder / "extra-endpoints.json").write_text(
        json.dumps(record, indent=2, allow_nan=False)
    )
    np.savez_compressed(
        folder / "extra-endpoints.npz",
        truth=target,
        delta=change,
        count=n,
        covered=available,
    )
    print(
        n.tolist(),
        int(available.sum()),
        [(s, round(v["endpoint_rmse"], 5)) for s, v in scores.items()],
    )


if __name__ == "__main__":
    main(sys.argv[1])
