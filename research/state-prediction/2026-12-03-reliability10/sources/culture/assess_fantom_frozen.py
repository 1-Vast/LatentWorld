"""Check the frozen temporal folds against FANTOM5 gene labels without using expression values."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import tarfile

import numpy as np
import pandas as pd


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compatible_labels(labels, info, gencode):
    # This deliberately broad coverage bound admits ambiguous aliases. Any remaining
    # absence also fails a stricter unambiguous-symbol reconstruction.
    by_name = defaultdict(set)
    by_ens = defaultdict(set)
    for symbol, aliases, refs in info.itertuples(index=False,name=None):
        names = {symbol} | (set(aliases.split("|")) if aliases != "-" else set())
        for name in names:
            by_name[name].update(names)
        for ens in re.findall(r"Ensembl:(ENSG\d+)", refs):
            by_ens[ens].update(names)
    by_tx = defaultdict(set)
    for gene_id, gene_name, tx in gencode.itertuples(index=False,name=None):
        by_tx[tx.split(".")[0]].update({gene_name}|by_ens[gene_id.split(".")[0]])
    reachable = set(labels)
    for name in labels:
        reachable.update(by_name.get(name,()))
        for alias in by_tx.get(name.split(".")[0],()):
            reachable.add(alias)
            reachable.update(by_name.get(alias,()))
    return reachable


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True,help="culture input directory")
    parser.add_argument("--bundle",type=Path,required=True,help="original frozen-runs.tar.gz")
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    original=args.data/"human_adipogenesis.npz"
    cage=args.data/"hg19.gene_phase1and2combined_counts.osc.txt.gz"
    gencode_file=args.data/"hg19_gencode_v19_attrs.txt.gz"
    info_file=args.data/"Homo_sapiens.gene_info.gz"
    protocol=Path(__file__).with_name("FANTOM5_PROTOCOL.md")
    with np.load(original,allow_pickle=False) as a:
        universe=set(a["genes"].tolist())
    labels=set(pd.read_csv(cage,sep="\t",comment="#",usecols=[0],dtype=str).iloc[:,0])
    info=pd.read_csv(info_file,sep="\t",usecols=["Symbol","Synonyms","dbXrefs"],dtype=str,keep_default_na=False)
    gencode=pd.read_csv(gencode_file,sep="\t",header=None,usecols=[0,1,4],dtype=str,keep_default_na=False)
    candidates=compatible_labels(labels,info[["Symbol","Synonyms","dbXrefs"]],gencode)
    exact_missing=sorted(universe-labels)
    unresolved=sorted(universe-candidates)
    assert unresolved, "Rank coverage may now close. Review identifiers and the locked protocol before scoring."
    rows=[]
    weights={}
    with tarfile.open(args.bundle) as archive:
        for fold in range(4):
            folder=f"runs/adipose/fold{fold}"
            files={name:archive.extractfile(f"{folder}/{name}").read() for name in ["freeze.json","base.npz","open.npz","direct.npz"]}
            config=json.loads(files["freeze.json"])
            features=set(config["features"])
            assert len(features)==64 and features<=universe
            weights[f"fold{fold}"]={k:hashlib.sha256(v).hexdigest() for k,v in files.items()}
            rows.append(dict(fold=f"fold{fold}",train=",".join(config["roles"]["train"]),dev=",".join(config["roles"]["dev"]),
                             original_test=",".join(config["roles"]["test"]),ridge_index=config["ridge"]["ridge"],features=len(features),
                             missing_exact=len(features-labels),missing_exact_symbols=",".join(sorted(features-labels)),
                             missing_even_with_alias_candidates=len(features-candidates),missing_original_rank_universe=len(exact_missing),
                             scorable=False))
    pd.DataFrame(rows).to_csv(args.out/"fantom5_prospective_folds.tsv",sep="\t",index=False)
    audit=dict(status="not_scorable_on_frozen_percentile_scale",independent_external_studies=1,scorable_folds=0,
               endpoint_scored=False,external_expression_values_used_to_test_eligibility=False,
               source_rows=len(labels),frozen_rank_universe=len(universe),exact_covered=len(universe&labels),
               missing_exact_count=len(exact_missing),missing_even_with_permissive_alias_support=len(unresolved),
               unrepresented_examples=unresolved[:25],rank_universe_missing_exact=exact_missing,
               candidate_policy="NCBI symbols and synonyms, hg19 GENCODE v19 transcript IDs, Ensembl gene IDs and old GENCODE gene names; even ambiguous candidates allowed in this optimistic bound only.",
               files_sha256={f.name:sha(f) for f in [original,cage,info_file,gencode_file,args.bundle,protocol]},
               frozen_sha256=weights,rmse=None)
    (args.out/"fantom5_prospective_audit.json").write_text(json.dumps(audit,indent=2)+"\n",encoding="utf8")
    print(audit["status"],"exact_missing",len(exact_missing),"unresolved",len(unresolved),"fold_missing",[r["missing_exact"] for r in rows])


if __name__ == "__main__":
    main()
