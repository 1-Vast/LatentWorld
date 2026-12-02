"""Match Cuomo plate trajectories to the immediately preceding horizon10 study."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def old_roles(raw):
    # Same row and shared-donor filters as 2026-12-02-latent-time10/verify_main.py.
    parts = {}
    for prefix in ("cu", "je"):
        if prefix == "cu":
            donors, groups = raw["cu_donor"], raw["cu_experiment"]
            valid = (raw["cu_cells"] >= 10).all(1) & np.isfinite(raw["cu_mean"]).all((1, 2))
            train = valid & (raw["cu_split"] == "train")
            test = valid & (raw["cu_split"] == "test")
            dev_groups = sorted(set(groups[train]), key=lambda v: hashlib.sha256(v.encode()).digest())[:3]
            dev = train & np.isin(groups, dev_groups)
        else:
            groups = raw["je_donor"]
            donors = np.array([v.split("-")[1].split("_")[0] for v in groups])
            valid = (raw["je_counts"] >= 10).all(1) & np.isfinite(raw["je_mean"]).all((1, 2))
            test = valid & (raw["je_unit"] == "pool1")
            train = valid & (raw["je_unit"] == "pool10") & ~np.isin(groups, groups[test])
            dev = train & np.array([hashlib.sha256(k.encode()).digest()[0] < 52 for k in groups])
        ix = np.flatnonzero(train | test)
        labels = np.where(test[ix], "test", np.where(dev[ix], "dev", "train"))
        parts[prefix] = pd.DataFrame(dict(row=ix, donor=donors[ix], culture=groups[ix], role=labels))
    joined = pd.concat(parts.values())
    test_donors = set(joined.loc[joined.role == "test", "donor"])
    dev_donors = set(joined.loc[joined.role == "dev", "donor"]) - test_donors
    result = parts["cu"]
    omit = ((result.role == "train") & result.donor.isin(test_donors | dev_donors)) | (
        (result.role == "dev") & result.donor.isin(test_donors))
    result.loc[omit, "role"] = "omit"
    return result


def audit(repo, directory, reports):
    old_input = repo / "research/2026-12-02-staged-world/drug/development-input.npz"
    frozen = repo / "research/2026-12-03-horizon10/development.json"
    lock = json.loads(frozen.read_bytes())["cuomo/temporal/fold0"]["freeze"]
    with np.load(old_input) as raw:
        roles = old_roles(raw)
        np.testing.assert_array_equal(raw["genes"], lock["features"])
    for label, expected in lock["roles"].items():
        assert sorted(roles.loc[roles.role == label, "culture"].unique()) == expected
    assert roles.role.value_counts().loc[["train", "dev", "test"]].tolist() == [33, 18, 18]
    official_roles = directory / "prior-roles.npz"
    if official_roles.exists():
        with np.load(official_roles) as official:
            for source_key, col in [("split", "role"), ("group", "culture"), ("donor", "donor"), ("rows", "row")]:
                np.testing.assert_array_equal(official["Cuomo_" + source_key], roles[col].to_numpy())
    roles.to_csv(reports / "previous-rows.tsv", sep="\t", index=False)
    used = roles[roles.role != "omit"]
    prior_expts = set(used.culture)
    prior_donors = set(used.donor)
    with np.load(directory / "cuomo-all-plates.npz") as panel:
        genes = panel["genes"].tolist()
        genes64 = lock["features"]
        assert len(genes64) == len(set(genes64)) == len(set(genes64) & set(genes)) == 64
        gene_indices = [genes.index(g) for g in genes64]
        frame = pd.DataFrame(dict(trajectory=panel["ids"], culture=panel["culture_ids"],
                                  donor=panel["donor_ids"], component=panel["groups"]))
        n = (panel["cells_per_plate"] > 0).sum(2)
        frame[[f"plates_{h}h" for h in panel["times"]]] = n
    frame = frame.merge(roles[["culture", "donor", "role"]], on=["culture", "donor"],
                        how="left", validate="one_to_one").fillna({"role": "absent"})
    frame["prior_culture_used"] = frame.culture.isin(prior_expts)
    frame["prior_donor_used"] = frame.donor.isin(prior_donors)
    all_donors_in_old_cultures = set(frame.loc[frame.prior_culture_used, "donor"])
    frame["donor_in_prior_culture"] = frame.donor.isin(all_donors_in_old_cultures)
    frame["origin_0h_window"] = (frame[["plates_0h", "plates_24h", "plates_48h"]] > 0).all(1)
    frame["origin_24h_window"] = (frame[["plates_24h", "plates_48h", "plates_72h"]] > 0).all(1)
    frame.to_csv(reports / "coverage-by-trajectory.tsv", sep="\t", index=False)
    records = []
    for culture, rows in frame.groupby("culture"):
        counts = roles.loc[roles.culture == culture, "role"].value_counts()
        record = dict(culture=culture, trajectories=len(rows), component=rows.component.iat[0],
                      **{k: int(counts.get(k, 0)) for k in ("train", "dev", "test", "omit")},
                      donors_shared_with_prior_rows=int(rows.prior_donor_used.sum()),
                      donors_in_prior_cultures=int(rows.donor_in_prior_culture.sum()))
        for origin, middle in ((0, 24), (24, 48)):
            w = rows[f"origin_{origin}h_window"]
            record[f"windows_{origin}h"] = int(w.sum())
            record[f"two_midplates_{origin}h"] = int((w & (rows[f"plates_{middle}h"] == 2)).sum())
            record[f"prior_donor_unused_windows_{origin}h"] = int((w & ~rows.prior_donor_used).sum())
        records.append(record)
    by = pd.DataFrame(records)
    by.to_csv(reports / "coverage-by-culture.tsv", sep="\t", index=False)
    summary = dict(reconstructed_old_row_counts=roles.role.value_counts().to_dict(),
                   checked_against_official_rows=official_roles.exists(),
                   matched_to_previous_frozen_culture_roles=lock["roles"],
                   genes_in_prior_order=genes64, indices_in_full_panel=gene_indices,
                   prior_64_recovered=len(gene_indices),
                   available_48h_windows={k: int(by[k].sum()) for k in (
                       "windows_0h", "windows_24h", "two_midplates_0h", "two_midplates_24h")},
                   outside_previous_cultures_with_windows=by[~by.culture.isin(prior_expts) &
                       ((by.windows_0h + by.windows_24h) > 0)].to_dict("records"))
    (reports / "previous-overlap.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k not in (
        "genes_in_prior_order", "indices_in_full_panel")}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("reports", type=Path)
    args = parser.parse_args()
    audit(args.repo, args.directory, args.reports)
