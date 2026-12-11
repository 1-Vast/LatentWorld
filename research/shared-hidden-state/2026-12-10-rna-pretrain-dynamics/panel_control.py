"""Post-hoc comparison of the observed mitochondrial panel with a non-MT- panel."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

import observe
import rna_flow as base


def paired_scores(original, nonmt):
    paired = {}
    for study, original_study in original["by_study"].items():
        paired[study] = {}
        for split in ("val", "test"):
            paired[study][split] = {}
            for method in ("blind", "stage", "swap", "fixed", "update", "fullrestart", "direct0", "direct8"):
                a = original_study[split][method]
                b = nonmt["by_study"][study][split][method]
                if a["n"] != b["n"] or a["pools"].keys() != b["pools"].keys():
                    raise ValueError("Compared endpoints have different culture support")
                pooled = {}
                for key in ("rmse", "mse", "within_mse", "within_r2"):
                    pooled[key] = dict(original=a[key], nonmt=b[key],
                                       nonmt_minus_original=b[key]-a[key] if a[key] is not None and b[key] is not None else None)
                culture_diff = {}
                for culture, c in a["pools"].items():
                    other = b["pools"][culture]
                    if c["n"] != other["n"]:
                        raise ValueError("Compared cultures have different window counts")
                    culture_diff[culture] = dict(n=c["n"], original_rmse=c["rmse"], nonmt_rmse=other["rmse"],
                                                 nonmt_minus_original_rmse=other["rmse"]-c["rmse"])
                paired[study][split][method] = dict(n=a["n"], macro=pooled, by_pool=culture_diff)
    return paired


def main(args):
    with args.catalog.open(encoding="utf-8-sig", newline="") as stream:
        catalog = list(csv.DictReader(stream, delimiter="\t"))
    genes = np.array([r["gene_id"] for r in catalog])
    symbols = np.array([r["gene_symbol"] for r in catalog])
    if len(set(genes)) != len(genes) or any(not s.strip() for s in symbols):
        raise ValueError("Catalog must identify every feature and its gene symbol")
    with np.load(args.capacity/"weights.npz", allow_pickle=False) as weights:
        shared = weights["shared_axes"]
        support = weights["support"]
        with np.load(args.edges, allow_pickle=False) as edges:
            np.testing.assert_array_equal(genes, edges["feature_names"])
            original, variance = observe.select_panel(edges, weights)
    is_mt = np.char.startswith(symbols, "MT-")
    if not is_mt[original].all():
        raise ValueError("The original training panel differs from the motivating all-MT- result")
    eligible = ~is_mt[shared]
    order = np.lexsort((shared[eligible], -variance[eligible]))[:8]
    nonmt = shared[eligible][order]
    if len(nonmt) != 8 or variance[eligible][order[-1]] <= 0:
        raise ValueError("Need eight varying non-MT- genes in the shared training panel")
    panels = {"original": original, "nonmt": nonmt}
    exclude = np.union1d(original, nonmt)
    expected = support.copy()
    expected[:, exclude] = False
    manifests, reports = {}, {}
    for key, panel in panels.items():
        folder = args.out/key
        run = argparse.Namespace(edges=args.edges, joint=args.joint, capacity=args.capacity, out=folder)
        observe.main(run, panel_indices=panel, evaluation_exclude=exclude)
        reports[key] = json.loads((folder/"summary.json").read_text(encoding="utf8"))
        manifests[key] = [dict(index=int(g), gene_id=str(genes[g]), gene_symbol=str(symbols[g]),
                               training_variance=float(v)) for g,v in zip(panel, reports[key]["panel_variance"])]
    with np.load(args.out/"original"/"predictions.npz") as a, np.load(args.out/"nonmt"/"predictions.npz") as b:
        for k in ("first", "last", "group_id", "trajectory_id", "split", "end_id", "donor_window"):
            np.testing.assert_array_equal(a[k], b[k])
        for archive, panel in ((a, original), (b, nonmt)):
            np.testing.assert_array_equal(archive["score_support"], expected)
            np.testing.assert_array_equal(archive["panel_indices"], panel)
        for k in ("end_rna", "blind_rna", "fullrestart_rna", "direct0_rna"):
            np.testing.assert_allclose(a[k], b[k], rtol=1e-10, atol=1e-10, equal_nan=True)
    report = dict(scope="Post-hoc follow-up motivated by all eight markers in the first panel starting with MT-. Same development cultures.",
                  definition="Current official gene symbol starts with the case-sensitive literal MT-. Nuclear-encoded mitochondrial genes may remain.",
                  catalog_sha256=base.file_hash(args.catalog), edge_sha256=reports["original"]["edge_sha256"],
                  shared_genes=len(shared), shared_mt_candidates=int(is_mt[shared].sum()),
                  panels=manifests, excluded_gene_ids=genes[exclude].tolist(), excluded_indices=exclude.tolist(),
                  scored_genes=reports["original"]["scored_genes"],
                  gain_penalty={name:r["selected_penalty"] for name,r in reports.items()},
                  direct_selection={name:r["direct_selection"] for name,r in reports.items()},
                  paired=paired_scores(reports["original"], reports["nonmt"]))
    (args.out/"summary.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("edges", "joint", "capacity", "catalog", "out"):
        parser.add_argument("--"+arg, type=Path, required=True)
    main(parser.parse_args())
