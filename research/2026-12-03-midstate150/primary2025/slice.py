"""Build the prespecified complete rectangle from availability, then read counts."""
import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch


PARENT = Path("/root/autodl-tmp/lcw_midstate150_20261203")
COLS = ["plate", "drug", "sample", "cell_line_id", "BARCODE_SUB_LIB_ID"]


def main():
    samples = pq.read_table("s2.pq").to_pandas().set_index("sample")
    labels = {}
    for key, row in samples.iterrows():
        if row.drug == "DMSO_TF":
            labels[key] = "control"
            continue
        try:
            parsed = (
                ast.literal_eval(row.drugname_drugconc)
                if isinstance(row.drugname_drugconc, str)
                else row.drugname_drugconc
            )
            if (
                len(parsed) == 1
                and len(parsed[0]) == 3
                and parsed[0][2] in ("uM", "µM")
            ):
                labels[key] = f"{row.drug}|{float(parsed[0][1]):g}uM"
        except (TypeError, ValueError, SyntaxError):
            continue
    files = [Path("full0.pq"), *sorted(Path().glob("control-*.pq"))]
    rows = []
    for path in files:
        t = pq.read_table(path, columns=COLS).to_pandas()
        t["file"] = str(path)
        t["row"] = np.arange(len(t))
        t["action"] = t["sample"].map(labels)
        rows.append(t)
    obs = pd.concat(rows, ignore_index=True).drop_duplicates("BARCODE_SUB_LIB_ID")
    assert set(obs.plate) == {"plate4"}
    counts = (
        obs.dropna(subset=["action"])
        .groupby(["cell_line_id", "action"])
        .size()
        .unstack(fill_value=0)
    )
    cov = counts.loc[counts.control >= 16].drop(columns="control") >= 16
    options = []
    for k in range(6, min(12, len(cov)) + 1):
        for seed in list(cov) + [None]:
            use = cov if seed is None else cov.loc[cov[seed]]
            lines = (
                use.sum(axis=1)
                .sort_values(ascending=False, kind="stable")
                .index[:k]
                .tolist()
            )
            if len(lines) < k:
                continue
            good = cov.loc[lines].all(axis=0)
            diversity = (
                cov.sum(axis=0)
                .where(good)
                .dropna()
                .sort_values(ascending=False, kind="stable")
            )
            actions = diversity.index[:12].tolist()
            if actions:
                options.append(
                    (len(lines) * len(actions), len(actions), lines, actions)
                )
    if not options:
        raise ValueError("no rectangle reaching 6 lines at n>=16")
    _, _, lines, actions = max(
        options, key=lambda q: (q[0], q[1], tuple(q[2]), tuple(q[3]))
    )
    lines = sorted(lines, key=lambda x: hashlib.sha256(x.encode()).digest())
    tests = lines[: max(2, round(len(lines) / 3))]
    testkeys = set(tests)
    assert set(lines) - testkeys and not set(actions) & {"control"}
    use = obs[
        obs.cell_line_id.isin(lines) & obs.action.isin(actions + ["control"])
    ].copy()
    aliases = (
        pq.read_table("lines.pq")
        .to_pandas()
        .set_index("Cell_ID_Cellosaur")
        .cell_name.to_dict()
    )
    ck = torch.load(
        PARENT / "run/paired-natural.pt", weights_only=True, map_location="cpu"
    )
    ensembl = {x: j for j, x in enumerate(ck["genes"])}
    g = pq.read_table("g2.pq").to_pandas()
    g["model"] = g.ensembl_id.map(ensembl)
    good = g.dropna(subset=["model"]).sort_values("model")
    assert good.ensembl_id.is_unique and good.token_id.is_unique
    maps = np.full(int(g.token_id.max()) + 1, -1, dtype=int)
    maps[good.token_id] = np.arange(len(good))
    meta = dict(
        revision="349e2a55f5538a3e73b32a06c6bdd8e9e87011e8",
        files={str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
        n_read=int(len(obs)),
        gene_axis=good.ensembl_id.tolist(),
        axis_source="pretraining Ensembl gene IDs",
        actions=actions,
        train_lines=[x for x in lines if x not in testkeys],
        test_lines=tests,
        names={x: aliases.get(x, x) for x in lines},
        counts=counts.loc[lines, ["control"] + actions].to_dict(orient="index"),
        plate="plate4",
        hours=24,
    )
    Path("panel-meta.json").write_text(json.dumps(meta, indent=2))
    arrays = []
    cell = []
    act = []
    code = []
    samples_out = []
    for f in files:
        take = use.loc[use.file == str(f)].sort_values("row")
        arr = pq.read_table(f, columns=["genes", "expressions"]).take(
            take.row.to_numpy()
        )
        for j, (_, r) in enumerate(take.iterrows()):
            t = np.asarray(arr["genes"][j].as_py()[1:], dtype=int)
            x = np.asarray(arr["expressions"][j].as_py()[1:], dtype=np.float32)
            assert len(t) == len(x) and len(x) > 0 and x.sum() > 0
            n = maps[t]
            ok = n >= 0
            feat = np.zeros(len(good), dtype=np.float32)
            feat[n[ok]] = np.log1p(x[ok] * (10000 / x.sum()))
            arrays.append(feat)
            cell.append(r.cell_line_id)
            act.append(r.action)
            code.append(r.BARCODE_SUB_LIB_ID)
            samples_out.append(r["sample"])
    np.savez_compressed(
        "expression.npz",
        x=np.stack(arrays),
        cell=cell,
        action=act,
        barcode=code,
        sample=samples_out,
        genes=good.ensembl_id.to_numpy(dtype=str),
    )
    print(len(arrays), len(good), lines, actions, flush=True)


if __name__ == "__main__":
    main()
