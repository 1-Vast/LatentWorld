"""Split-cell repeatability of WM989 pseudobulk RNA and same-prefix drug contrasts."""
import argparse
import csv
import gzip
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.io import mmread


ROUTES = {"cis": ("cistocis","cistococl2","cistodabtram"),
          "cocl2": ("cocl2tocis","cocl2tococl2","cocl2todabtram"),
          "dabtram": ("dabtramtocis","dabtramtococl2")}


def table(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f,delimiter="\t"))


def names(path):
    x = path.read_text(encoding="utf-8-sig").splitlines()
    if x and x[0] == "gene":
        x = x[1:]
    if not x or len(set(x)) != len(x) or any(not k or "\t" in k for k in x):
        raise ValueError(f"Expected one distinct gene per line in {path}")
    return x


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_split(path, keys, original_n, genes):
    stem = path.name.split(".mtx")[0]
    rows = table(path.with_name(stem+".tsv"))
    if [(r["library"],r["clone"]) for r in rows] != keys:
        raise ValueError(f"Group identity/order mismatch in {stem}")
    n = np.array([[int(r["n_A"]),int(r["n_B"])] for r in rows])
    if np.any(n<0) or not np.array_equal(n.sum(1),original_n) or np.any(abs(n[:,0]-n[:,1])>1):
        raise ValueError(f"Cell halves incompatible with the archived counts in {stem}")
    with (gzip.open if path.suffix == ".gz" else open)(path,"rb") as f:
        matrix = sparse.csr_matrix(mmread(f))
    if matrix.shape != (2*len(keys),len(genes)) or np.any(matrix.data<0) or not np.all(
            np.isfinite(matrix.data) & (matrix.data == np.floor(matrix.data))):
        raise ValueError(f"Invalid raw UMI half-sums or orientation in {stem}")
    rowsums = np.asarray(matrix.sum(1)).ravel()
    ncells = n.T.ravel()
    if np.any((ncells == 0) & (rowsums != 0)):
        raise ValueError(f"A zero-cell half has counts in {stem}")
    total = (matrix[:len(keys)] + matrix[len(keys):]).tocsr()
    scale = np.divide(10000.,rowsums,out=np.zeros(len(rowsums)),where=rowsums>0)
    norm = matrix.multiply(scale[:,None]).tocsr()
    norm.data = np.log1p(norm.data)
    complete = (rowsums.reshape(2,-1).T > 0)
    return n, complete, total, (norm[:len(keys)],norm[len(keys):])


def agreement(a,b):
    """Cross-half product and agreement. A zero denominator has no direction."""
    aa, bb, ab = np.mean(a*a), np.mean(b*b), np.mean(a*b)
    return dict(cross_product=float(ab), split_rmse=float(np.sqrt(np.mean((a-b)**2))),
                normalized_cross_product=float(2*ab/(aa+bb)) if aa+bb>0 else None)


def interaction(a,b):
    u,v = a-a.mean(0), b-b.mean(0)
    result = agreement(u,v)
    n = len(a)
    # Average over all distinct unordered clone pairs; no independent-pair assumption.
    result["clone_double_difference_cross_product"] = float(2*n/(n-1)*result["cross_product"])
    result["same_clone_split_rmse"] = float(np.sqrt(np.mean((a-b)**2)))
    pa, pb = (a.sum(0)-a)/(n-1), (b.sum(0)-b)/(n-1)
    result["other_clones_common_split_rmse"] = float(np.sqrt((np.mean((pa-b)**2)+np.mean((pb-a)**2))/2))
    gram = u@v.T / a.shape[1]
    # Delete one distinct clone, retaining the same stored biological libraries and gene set.
    if n >= 3:
        omit = (np.trace(gram)-np.diag(gram))/(n-1)-np.diag(gram)/(n-1)**2
        result["delete_one_clone_cross_product_range"] = [float(omit.min()),float(omit.max())]
    else:
        result["delete_one_clone_cross_product_range"] = None
    return result


def measure(halves, cols, rows):
    a,b = [halves[h][rows][:,cols].toarray() for h in (0,1)]
    return a,b


def triplet(halves, cols, lookup, libs, clones):
    measurements = [measure(halves,cols,[lookup[lib,c] for c in clones]) for lib in libs]
    out = {}
    for lib,(a,b) in zip(libs,measurements):
        out[lib] = dict(pseudobulk=agreement(a,b), common_profile=agreement(a.mean(0),b.mean(0)),
                        within_library_centered=agreement(a-a.mean(0),b-b.mean(0)) if len(a)>1 else None)
    a = measurements[1][0]-measurements[2][0]
    b = measurements[1][1]-measurements[2][1]
    return dict(group_means=out, common_suffix_difference=agreement(a.mean(0),b.mean(0)),
                uncentered_suffix_difference=agreement(a,b),
                clone_by_suffix=interaction(a,b) if len(a)>1 else None)


def axes(genes, total, keys, selected):
    if selected:
        requested = names(selected)
        indices = {g:i for i,g in enumerate(genes)}
        if not set(requested).issubset(indices):
            raise ValueError("Fixed panel contains genes absent from the archived count axis")
        return {"fixed": np.array([indices[g] for g in requested])}
    # A descriptive axis determined by the available measured first-stage libraries alone.
    # Equal first-stage libraries and equal clones in each. No outcome variance selection.
    abundance = []
    for lib in ROUTES:
        i = [j for j,(p,_) in enumerate(keys) if p == lib]
        x = total[i].astype(float)
        mass = np.asarray(x.sum(1)).ravel()
        if not len(i) or np.any(mass<=0):
            raise ValueError("Empty first-stage group")
        abundance.append(np.asarray(x.multiply(1/mass[:,None]).mean(0)).ravel())
    avg = np.mean(abundance,axis=0)
    return {"prefix64": np.argsort(-avg,kind="stable")[:64], "all_genes": np.arange(len(genes))}


def official_targets(run, keys, genes, original_n, total):
    with np.load(run/"units.npz",allow_pickle=False) as u:
        if list(zip(u["library"].astype(str),u["clone"].astype(str))) != keys:
            raise ValueError("Model archive and half-sums use different clone/library group axes")
        np.testing.assert_array_equal(u["raw_gene_name"],genes)
        np.testing.assert_array_equal(u["cell_count"],original_n)
        fold_id = u["fold"]
    mass = np.asarray(total.sum(1)).ravel()
    full = total.multiply((10000./mass)[:,None]).tocsr()
    full.data = np.log1p(full.data)
    panels = []
    for fid in np.unique(fold_id):
        with np.load(run/f"fold_{fid}.npz",allow_pickle=False) as f:
            idx = f["abundance_order"][16:]
            np.testing.assert_array_equal(np.asarray(genes)[idx], f["genes_target"])
            for key in sorted(k for k in f.files if k.endswith("_paired_test")):
                pair = key[:-len("_paired_test")]
                if pair+"_truth" not in f:
                    continue  # Original model did not score this fold/route.
                rows = f[key]
                if not np.all(fold_id[rows] == fid):
                    raise ValueError(f"Clone-fold mismatch for {pair}")
                observed = (full[rows[:,1]][:,idx]-full[rows[:,2]][:,idx]).toarray()
                np.testing.assert_allclose(observed,f[pair+"_truth"],atol=1e-10,rtol=1e-10)
                panels.append((int(fid), pair, rows, idx, f[pair+"_training_pair_mean"]))
    return panels


def official_scores(panels, halves, eligible):
    records, pooled = {}, {}
    for fold,pair,rows,cols,mean in panels:
        r = rows[eligible[rows].all(1)]
        key = f"{fold}/{pair}"
        item = dict(archived=len(rows),eligible=len(r))
        records[key] = item
        if not len(r):
            continue
        a,b = [(h[r[:,1]][:,cols]-h[r[:,2]][:,cols]).toarray() for h in halves]
        x,y = a-mean,b-mean
        # Held clones use their own fold's learned axis and its original training common response.
        # Pool only scalar per-clone errors/products across folds, never different genes by position.
        cross = np.mean(x*y,axis=1)
        energy = (np.mean(x*x,axis=1)+np.mean(y*y,axis=1))/2
        item.update(common_suffix_difference=agreement(a.mean(0),b.mean(0)),
                    residual_from_training_common=agreement(x,y),
                    clone_by_suffix=interaction(a,b) if len(r)>=2 else None)
        pooled.setdefault(pair,[]).append(np.column_stack((cross,energy)))
    by_route = {}
    for pair, pieces in pooled.items():
        data = np.vstack(pieces)
        cross,energy = data.mean(0)
        leave = (data[:,0].sum()-data[:,0])/(len(data)-1) if len(data)>=2 else None
        by_route[pair] = dict(eligible_held_clones=len(data), residual_cross_product=float(cross),
                              normalized_cross_product=float(cross/energy) if energy>0 else None,
                              delete_one_held_clone_residual_product_range=(
                                  [float(leave.min()),float(leave.max())] if leave is not None else None))
    return dict(folds=records, per_route=by_route,
                route_equal_residual_cross_product=float(np.mean([r["residual_cross_product"]
                                                for r in by_route.values()])) if by_route else None)


def main(args):
    rows = table(args.root/"groups.tsv")
    keys = [(r["library"],r["clone"]) for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("Repeated library/clone group")
    genes = names(args.root/"genes.tsv")
    original_n = np.array([int(r["n"]) for r in rows])
    lookup = {k:i for i,k in enumerate(keys)}
    files = sorted([*args.root.glob("split_*.mtx"),*args.root.glob("split_*.mtx.gz")])
    if not files or len({p.name.split(".mtx")[0] for p in files}) != len(files):
        raise ValueError("Expected at least one uniquely named split_*.mtx[.gz]")
    reference = sparse.load_npz(args.reference).tocsr() if args.reference else None
    if reference is not None and reference.shape != (len(keys),len(genes)):
        raise ValueError("Raw reference group/gene axis differs")
    result = dict(groups=len(keys), all_genes=len(genes), group_table_sha256=sha(args.root/"groups.tsv"),
                  gene_table_sha256=sha(args.root/"genes.tsv"), reference_sha256=sha(args.reference) if args.reference else None,
                  normalization="Within each half, sum raw UMIs by clone/library, divide by all-gene UMI total, then log1p(CP10k).",
                  design="Identical prefix and both 28-day suffix libraries must each meet the cell threshold in both halves. Half A and B are disjoint cells within the same biological library. Hash partitions reuse the same cells.",
                  interpretation="Products use equal clones and genes; a shared fixed library offset can contribute to the common response. Positive centered products describe clone-specific reproducibility within these libraries. Low or negative estimates are compatible with weak signal or high sampling noise. Delete-one ranges are sensitivity measures, not confidence intervals for cultures.",
                  splits={})
    panel = None
    official = None
    stability = {}
    for path in files:
        n,complete,total,halves = read_split(path,keys,original_n,genes)
        if reference is None:
            reference = total
        if (total != reference).nnz:
            raise ValueError(f"Raw summed halves differ from the other partitions/reference in {path.name}")
        if panel is None:
            panel = axes(genes,reference,keys,args.panel)
            result["panels"] = {name:dict(size=len(idx),genes=[genes[i] for i in idx] if name!="all_genes" else None)
                                for name,idx in panel.items()}
            if args.run:
                official = official_targets(args.run,keys,genes,original_n,reference)
                result["official_scope"] = ("Matching original held clone rows and 64-gene endpoint axes. "
                    "A residual relative to the training common response includes errors in that common response. "
                    "Only the separately centered clone-by-suffix component removes shared fold/route offsets.")
        stem = path.name.split(".mtx")[0]
        split = dict(matrix_sha256=sha(path), cells_sha256=sha(path.with_name(stem+".tsv")), strata={})
        result["splits"][stem] = split
        for k in (1,2,3):
            eligible = (n.min(1)>=k) & complete.all(1)
            members = {lib:{c for i,(p,c) in enumerate(keys) if p==lib and eligible[i]} for lib in {p for p,_ in keys}}
            records = {}
            seen = set()
            for prefix,suffixes in ROUTES.items():
                for left,right in itertools.combinations(suffixes,2):
                    libs = (prefix,left,right)
                    clones = sorted(set.intersection(*(members.get(lib,set()) for lib in libs)))
                    seen.update(clones)
                    route = "/".join(libs)
                    row = dict(clones=len(clones),clone_ids=clones,
                               eligible_half_cells={lib:n[[lookup[lib,c] for c in clones],:].sum(0).tolist() for lib in libs},
                               panels={})
                    records[route] = row
                    for name,cols in panel.items():
                        values = triplet(halves,cols,lookup,libs,clones) if clones else None
                        row["panels"][name] = values
                        if values and values["clone_by_suffix"]:
                            product = values["clone_by_suffix"]["cross_product"]
                            stability.setdefault(f"{k}/{name}/{route}",[]).append(product)
            split["strata"][str(k)] = dict(minimum_cells_per_half_per_library=k,
                supported_routes=sum(r["clones"]>0 for r in records.values()),
                routes_with_clone_interaction=sum(r["clones"]>=2 for r in records.values()),
                unique_clones=len(seen),clone_route_records=sum(r["clones"] for r in records.values()),routes=records)
            if official is not None:
                split["strata"][str(k)]["official_held_targets"] = official_scores(official,halves,eligible)
    result["centered_product_across_reused_partitions"] = {
        key:dict(partitions=len(x),mean=float(np.mean(x)),minimum=min(x),maximum=max(x),
                 positive=sum(v>0 for v in x)) for key,x in stability.items()}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",required=True,type=Path,help="groups.tsv, genes.tsv, split_*.mtx[.gz] and split_*.tsv")
    parser.add_argument("--out",required=True,type=Path,help="Diagnostic JSON")
    parser.add_argument("--panel",type=Path,help="Fixed, one-gene-per-line outcome-blind panel; default first-stage 64 and all genes")
    parser.add_argument("--reference",type=Path,help="Optional original CSR counts NPZ (group x gene, matching order)")
    parser.add_argument("--run",type=Path,help="Optional fitted RNA run containing units.npz and fold_*.npz")
    main(parser.parse_args())
