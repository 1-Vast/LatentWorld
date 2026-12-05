"""Authenticate PBMC gene labels across independently held vehicle-cell donors."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.sparse import csr_matrix

from kaggle import read_col


def signatures(x):
    packed = np.ascontiguousarray(np.packbits(x, axis=1))
    return [row.tobytes() for row in packed]


def unique_rows(values):
    groups=defaultdict(list)
    for k,v in enumerate(values):
        groups[v].append(k)
    return {v:k[0] for v,k in groups.items() if len(k)==1}


def gradable(ref,obs,donor):
    yes = np.ones(ref.shape[1],dtype=bool)
    for d in np.unique(donor):
        block=obs[donor==d]
        n=block.sum(0)
        yes &= (n>=4)&(n<=len(block)-4)
    return np.all(obs==ref,axis=0)&yes


def run(path, ranged=False):
    assay = np.load(path/"kaggle-obs.npz")
    target_rows = np.flatnonzero(assay["condition2"]=="control")
    genes = assay["gene"]
    observed = np.load(path/"kaggle-expr.npy",mmap_mode="r")[target_rows]>0
    if ranged:
        from range_h5 import PublicFile
        source=PublicFile(path/"op-cache")
    else:
        source=path/"op-source.h5ad"
    with h5py.File(source, "r") as f:
        g=f["var"]
        original=read_col(g[g.attrs["_index"]]).astype(str)
        lookup = unique_rows(original)
        cols = np.array([lookup.get(g,-1) for g in genes])
        overlap = cols>=0
        # Ascertain features for cell identity using only vehicle prevalence.
        prevalence=observed.mean(0)
        eligible=np.flatnonzero(overlap & (prevalence>.12) & (prevalence<.88))
        rng=np.random.default_rng(12031)
        shuffled=rng.permutation(eligible)
        n=min(192,len(eligible)//2)
        if n<64:
            raise ValueError("insufficient independent candidate barcode features")
        anchors=[np.sort(shuffled[:n]),np.sort(shuffled[n:2*n])]
        target_keys=[unique_rows(signatures(observed[:,idx])) for idx in anchors]
        src=f["X"]
        drug=read_col(f["obs/sm_name"]).astype(str)
        eligible_src=np.isin(np.char.lower(drug),["dmso","control","dimethyl sulfoxide"])
        if not eligible_src.any():
            raise ValueError(f"vehicle label missing: {np.unique(drug)[:15]}")
        donor=read_col(f["obs/donor_id"]).astype(str)
        ptr=src["indptr"][:]
        maps=[defaultdict(list),defaultdict(list)]
        detected=[]
        sr=[]
        # Retain only source vehicle observations which match a unique barcode signature.
        for start in range(0,len(drug),1024):
            end=min(start+1024,len(drug))
            ii=np.flatnonzero(eligible_src[start:end])
            if not len(ii):continue
            l,r=ptr[start],ptr[end]
            mat=csr_matrix((src["data"][l:r],src["indices"][l:r],ptr[start:end+1]-l),
                           shape=(end-start,len(original)))[ii]
            match=[np.array([k.get(v,-1) for v in signatures(mat[:,cols[idx]].toarray()>0)])
                   for idx,k in zip(anchors,target_keys)]
            keep=np.flatnonzero((match[0]>=0)|(match[1]>=0))
            if not len(keep):continue
            ref=mat[keep].toarray()>0
            base=len(sr)
            for j,k in enumerate(keep):
                for table,assignment in zip(maps,match):
                    if assignment[k]>=0: table[int(assignment[k])].append(base+j)
            sr.extend(start+ii[keep])
            detected.extend(ref)
        sr=np.asarray(sr,dtype=int)
        if len(sr)==0: raise ValueError("no source vehicles link through either independent measurement bank")
        detected=np.stack(detected)
        reports=[]
        pass_banks=[]
        uniques=[]
        for n_bank,table in enumerate(maps):
            one={i:k[0] for i,k in table.items() if len(k)==1}
            uniques.append(one)
            tgt=np.array(sorted(one),dtype=int)
            ref=np.array([one[i] for i in tgt])
            if len(ref)<64:raise ValueError("insufficient matched vehicles")
            src_d=donor[sr[ref]]
            target_d=assay["donor_id"][target_rows[tgt]]
            pairing=Counter(zip(src_d,target_d))
            if any(len(set(target_d[src_d==k]))>1 for k in np.unique(src_d)):
                raise ValueError("cross-source donor inconsistencies")
            if len(np.unique(src_d))<2:raise ValueError("insufficient independent donors")
            # The matching bank is excluded from its own gene identity confirmation.
            refs=detected[ref]
            comparable=refs[:,cols.clip(min=0)]
            full_unique=unique_rows(signatures(refs.T))
            specific=np.array([full_unique.get(k,-1) for k in signatures(observed[tgt].T)])==cols
            valid=gradable(comparable,observed[tgt],src_d)&specific
            valid[anchors[n_bank]]=False
            valid &= overlap
            pass_banks.append(valid)
            perm=np.random.default_rng(825+n_bank).permutation(tgt)
            shuffled=gradable(comparable,observed[perm],src_d)&overlap
            reports.append(dict(matched=len(tgt), matched_donor_counts={str((str(k[0]),str(k[1]))):int(v) for k,v in pairing.items()},
                               verified_excluding_own_anchors=int(valid.sum()),permuted_matches=int(shuffled.sum())))
        common=set(uniques[0])&set(uniques[1])
        if any(uniques[0][k]!=uniques[1][k] for k in common):raise ValueError("independent cell assignments disagree")
        good=pass_banks[0]|pass_banks[1]
        schema=np.load("/root/autodl-tmp/lcw_multistream_20261203/fusion/schema.npz")
        packet=dict(source_vehicle_cells=int(eligible_src.sum()),study_vehicle_cells=len(target_rows),
                    source_symbols=len(original),nominal_overlapping_symbols=int(overlap.sum()),
                    molecular_identity_anchors_per_bank=n,matching_banks_agree=len(common),
                    source_record="public/neurips-2023-competition/sc_counts_processed.h5ad",
                    source_version="bT1mUW8P6NoIb2uRz_W1dZ9UnzpI5sTv",
                    parent_multipart_etag="ed64d35eaae05a5b836bc85ac2d9117c-420",
                    verified_columns=int(good.sum()),pretrained_verified=int(np.isin(genes[good],schema["symbol"]).sum()),
                    banks=reports)
        print(json.dumps(packet,indent=2))
        (path/"verified-symbols.json").write_text(json.dumps(packet,indent=2))
        np.savez_compressed(path/"verified-symbols.npz",verified_columns=np.flatnonzero(good), genes=genes[good])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--panel",type=Path,default=Path("."))
    parser.add_argument("--ranged",action="store_true")
    args=parser.parse_args()
    run(args.panel,args.ranged)
