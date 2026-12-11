"""Replace the single unmeasured Blake non-MT marker using source training variance only."""
import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import external as ext
import future_update as future
import observe
import rna_flow as base


def choose(source_panel,coverage,catalog,genes,excluded):
    with catalog.open(encoding="utf-8-sig",newline="") as stream:
        table = list(csv.DictReader(stream,delimiter="\t"))
    np.testing.assert_array_equal([v["gene_id"] for v in table],genes)
    symbols = np.array([v["gene_symbol"] for v in table])
    original = source_panel["panel_indices"]
    missing = original[~coverage[original]]
    if len(missing) != 1 or symbols[missing[0]] != "RPS4Y1":
        raise ValueError("The registered intervention replaces exactly the unavailable RPS4Y1 marker")
    shared = source_panel["shared_axes"]
    var = source_panel["shared_training_variance"]
    valid = coverage[shared] & ~np.char.startswith(symbols[shared],"MT-") & ~np.isin(shared,excluded)
    candidates = np.flatnonzero(valid)
    best = candidates[np.lexsort((shared[candidates],-var[candidates]))[0]]
    extra = int(shared[best])
    panel = original.copy()
    panel[panel==missing[0]] = extra
    assert len(set(panel))==8 and coverage[panel].all()
    return panel,extra,dict(removed=genes[missing[0]],removed_symbol=symbols[missing[0]],added=genes[extra],
                             added_symbol=symbols[extra],variance=float(var[best]),source_candidates=len(candidates))


def make_panel(q,c,d,orig,panel,excluded):
    first,last = orig["first"],orig["last"]
    short = np.flatnonzero(q["horizon"]==1)
    short = short[np.argsort(q["query_parent"][short])]
    np.testing.assert_array_equal(q["query_parent"][short],np.arange(len(first)))
    np.testing.assert_array_equal(q["source_edge"][short],first)
    np.testing.assert_array_equal(q["cut_edge"][short],last)
    np.testing.assert_array_equal(d["source_id"][first],q["source_id"][short])
    stage = c["stage_index"][last]
    forecast = q["mid_z"][short]@c["predict4_reader_slope"][:,panel]+c["predict4_reader_bias"][panel]
    forecast += c["rna_reference"][np.ix_(stage,panel)]
    measured = d["source_rna"][np.ix_(last,panel)]
    # The source-width benchmark can see the full training RNA target, as in the
    # published panel comparator. The trained native_K control sees the same half as future_K.
    support = c["support"]
    tag = np.column_stack((q["source_hours"][short],q["cut_hours"][short]-q["source_hours"][short],
                           q["hours_after_cut"][short]))
    strong = np.full((len(first),len(q["feature_names"])),np.nan)
    save = dict(panel_indices=panel)
    for s in range(len(c["studies"])):
        rows = np.flatnonzero(q["study"][short]==s)
        axes = np.flatnonzero(support[s])
        src = d["source_rna"][np.ix_(first[rows],axes)]
        target = q["truth"][np.ix_(short[rows],axes)]
        fit = observe.direct_fit([src,d["source_z"][first[rows]],measured[rows]],
            target,axes,tag[rows],q["split"][short[rows]],q["group_id"][short[rows]],
            q["trajectory_id"][short[rows]],~np.isin(axes,excluded),save,f"direct_s{s}")
        strong[np.ix_(rows,axes)] = fit["direct8"]
    spec = dict(first=first,last=last,panel_indices=panel,measured_panel=measured,
                forecast_panel=forecast,donor_window=orig["donor_window"],direct8_rna=strong)
    return spec,save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("nodes","edges","capacity","panel-control","future","catalog","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    q = ext.load(args.future/"queries.npz")
    check = json.loads((args.future/"summary.json").read_text())
    assert check["edge_hash"] == base.file_hash(args.edges)
    assert check["capacity_weights_sha"] == base.file_hash(args.capacity/"weights.npz")
    assert check["panels_summary_sha"] == base.file_hash(args.panel_control/"summary.json")
    # Read only the independent platform's coverage and gene order before selecting the panel.
    cov = ext.load(args.nodes,("observed","feature_names"))
    np.testing.assert_array_equal(cov["feature_names"],q["feature_names"])
    coverage = cov["observed"] if cov["observed"].ndim==1 else cov["observed"].all(axis=0)
    old = ext.load(args.panel_control/"nonmt"/"weights.npz")
    excluded = np.flatnonzero(q["gene_half"]<0)
    assert len(excluded)==16
    panel,extra,decision = choose(old,coverage,args.catalog,q["feature_names"],excluded)
    # Preserve every other gene's original assignment; no re-hash after removing one gene.
    q["gene_half"][extra] = -1
    excluded = np.flatnonzero(q["gene_half"]<0)
    assert len(excluded)==17
    c = ext.load(args.capacity/"weights.npz")
    d = ext.load(args.edges,("source_rna","source_z","source_id","source_time_hours","elapsed_hours"))
    orig = ext.load(args.panel_control/"nonmt"/"predictions.npz",("first","last","donor_window"))
    spec,reg = make_panel(q,c,d,orig,panel,excluded)
    root = args.out/"source_fit"
    root.mkdir(exist_ok=True)
    np.savez_compressed(root/"direct_weights.npz",**reg)
    np.savez_compressed(root/"source_panel.npz",**spec,excluded=excluded,gene_half=q["gene_half"])
    for mode in future.MODES:
        for half,name in enumerate(("A_to_B","B_to_A")):
            future.train(q,d,c,spec,mode,half,root/"nonmt"/mode/name)
    # Only after all source training is complete are the external expression, latent and endpoints loaded.
    nodes = ext.checked_nodes(ext.load(args.nodes),q["feature_names"])
    source = np.flatnonzero(c["studies"]=="Cuomo").item()
    result = dict(panel_decision=decision,common_excluded_indices=excluded.tolist(),nodes_sha=base.file_hash(args.nodes),
                  source_fit_genes="Opposite training gene half unchanged except the replacement marker excluded from both.",
                  source_direct="native and time_direct use the same future supervision as future_K; direct8 has all source target labels.")
    for label,path,params,drop in (("old7",args.future,old,None),("adapted8",root,reg,None),
                                   ("adapted8_drop_new",root,reg,extra)):
        cfg = SimpleNamespace(out=args.out,future=path)
        result[label] = ext.evaluate(label,nodes,c,q,{"nonmt":params},cfg,source,drop_marker=drop)
    for mode in future.MODES:
        for split in ("A_to_B","B_to_A"):
            path = Path("nonmt")/mode/split/"predictions.npz"
            r = [ext.load(args.out/name/path,("scored","blind_rna","panel_mask")) for name in
                 ("old7","adapted8","adapted8_drop_new")]
            for a in r[1:]:
                np.testing.assert_array_equal(a["scored"],r[0]["scored"])
                np.testing.assert_array_equal(a["blind_rna"],r[0]["blind_rna"])
            for a,n in zip(r,(7,8,7)):
                assert np.all(a["panel_mask"].sum(axis=1)==n)
    result["verified"] = True
    (args.out/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(decision),flush=True)


if __name__=="__main__":
    main()
