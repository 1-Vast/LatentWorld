"""Annotate measured scTIE peaks in the existing 128-bin panel with fixed JASPAR motifs."""
import concurrent.futures
import json
import time
from pathlib import Path

import h5py
import numpy as np
import requests
from scipy.sparse import csc_matrix, csr_matrix

OUT = Path(__file__).resolve().parent
DATA = OUT.parent / "2026-12-02-staged-world/pretrain/data"
IDS = "MA0139.1 MA0143.3 MA0142.1 MA0047.3 MA0035.4 MA0036.3 MA0099.3 MA0098.3 MA0144.2 MA0108.2 MA0493.1 MA0523.1 MA0138.2 MA0079.3 MA0039.4 MA0102.3".split()


def fetch(url):
    for attempt in range(4):
        try:
            res = requests.get(url, timeout=22)
            if res.status_code == 404:
                return None
            res.raise_for_status()
            return res.json()
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def main():
    with np.load(DATA / "sctie.npz") as panel:
        bins = set(panel["feature"])
        groups, barcodes = panel["group"], panel["barcode"]
    files = sorted(DATA.glob("GSM*filtered_feature_bc_matrix.h5"))
    assert len(files) == 7
    regions, by_sample = {}, {}
    for path in files:
        with h5py.File(path) as h:
            feat = h["matrix/features"]
            atac = feat["feature_type"].asstr()[:] == "Peaks"
            all_ids = feat["id"].asstr()[:]
            selected = []
            for i in np.flatnonzero(atac):
                chrom, coords = all_ids[i].split(":")
                lo, hi = map(int, coords.split("-"))
                key = f"{chrom}:{5000*((lo+hi)//10000)}"
                if key in bins:
                    selected.append((i, key, lo, hi))
                    low, high = regions.get(key, (lo, hi))
                    regions[key] = min(lo, low), max(hi, high)
            by_sample[path] = selected
    cache = OUT / "reference.json"
    if cache.exists():
        ref = json.loads(cache.read_text())
    else:
        jobs = {k:f"https://api.genome.ucsc.edu/getData/sequence?genome=mm10;chrom={k.split(':')[0]};start={v[0]};end={v[1]}" for k,v in regions.items()}
        jobs.update({k:f"https://jaspar.elixir.no/api/v1/matrix/{k}/" for k in IDS})
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
            responses = dict(zip(jobs, ex.map(fetch, jobs.values())))
        ref = {"regions":{k:[*v,responses[k]["dna"].upper()] for k,v in regions.items()},
               "profiles":{k:responses[k] for k in IDS if responses[k] is not None},
               "unavailable":[k for k in IDS if responses[k] is None], "urls":jobs}
        cache.write_text(json.dumps(ref))
    motifs = sorted(ref["profiles"])
    assert len(motifs) >= 8
    lookup = np.full(256, 4, dtype=np.int8)
    lookup[[ord(c) for c in "ACGT"]] = range(4)
    pwms = []
    for motif in motifs:
        counts = np.asarray([ref["profiles"][motif]["pfm"][c] for c in "ACGT"], float)
        weights = np.log2(4 * (counts + .25)/(counts.sum(0) + 1))
        pwms.append((weights, .8 * weights.max(0).sum()))
    calls = {}
    for key, lo, hi in sorted({(k,l,r) for sel in by_sample.values() for _,k,l,r in sel}):
        start, end, seq = ref["regions"][key]
        assert start <= lo < hi <= end and len(seq) == end - start
        nucleotides = lookup[np.frombuffer(seq[lo-start:hi-start].encode(), dtype=np.uint8)]
        matches = []
        for weights, cutoff in pwms:
            width = weights.shape[1]
            found = False
            if len(nucleotides) >= width:
                windows = np.lib.stride_tricks.sliding_window_view(nucleotides, width)
                for strand in (weights, weights[::-1, ::-1]):
                    padded = np.vstack([strand, np.full(width, -np.inf)])
                    if np.max(padded[windows, np.arange(width)].sum(1)) >= cutoff:
                        found = True
                        break
            matches.append(found)
        calls[key,lo,hi] = matches
    matrix = np.empty((len(barcodes),len(motifs)), np.float32)
    metadata = {}
    for path, peaks in by_sample.items():
        label = path.name.split("_Day_")[1].split("_")[0]
        rows = np.flatnonzero(groups == label)
        with h5py.File(path) as h:
            g = h["matrix"]
            m = csc_matrix((g["data"][:], g["indices"][:], g["indptr"][:]), shape=tuple(g["shape"][:]))
            index = {b:i for i,b in enumerate(g["barcodes"].asstr()[:])}
            observed = m[:,[index[b.split(":",1)[1]] for b in barcodes[rows]]]
            atac = g["features/feature_type"].asstr()[:] == "Peaks"
            denom = np.asarray(observed[atac].sum(axis=0)).ravel()
            weight = np.array([calls[key,lo,hi] for _,key,lo,hi in peaks],dtype=float)
            values = observed[[p[0] for p in peaks]].T @ csr_matrix(weight)
            matrix[rows] = np.log1p(10000*values.toarray()/np.maximum(1,denom[:,None]))
            metadata[label] = {"peaks":len(peaks),"motif_positive_peaks":weight.sum(axis=0).astype(int).tolist()}
    assert np.isfinite(matrix).all()
    np.savez_compressed(OUT / "motif.npz", a=matrix, barcode=barcodes, motif=motifs)
    (OUT / "motif_meta.json").write_text(json.dumps({"build":"mm10","motifs":motifs,
        "names":[ref["profiles"][m]["name"] for m in motifs],"unavailable":ref["unavailable"],
        "unique_peaks":len(calls),"regions":len(regions),"groups":metadata},indent=2))
    print("motif",matrix.shape,"unique peaks",len(calls),"regions",len(regions),flush=True)


if __name__ == "__main__":
    main()
