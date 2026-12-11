"""Check cross-replicate energies and withheld-target independence of drug rankings."""
import hashlib
import json
from pathlib import Path
import numpy as np
import combinations as c
import library
import replicates
import transport


def run():
    state, genes, _ = c.load()
    data = replicates.samples(genes)
    bins = {l:np.array_split(np.argsort(np.mean([data[l,"DMSO",0,r] for r in "ABC"],axis=0)),10)
            for l in c.LINES}
    archive = json.loads(Path("replicates.json").read_text())
    archives = np.load("library-results.npz")
    errors, invariance, scoring = [], [], []
    for line in c.LINES:
        for pair in c.PAIRS:
            key = line, pair
            terms = []
            for r in "ABC":
                other = [v for v in "ABC" if v != r]
                panel = np.stack([data[line,a,24,r]-data[line,"DMSO",24,r] for a in pair],axis=1)
                y = [data[line,pair,24,v]+data[line,"DMSO",24,v]-
                     data[line,pair[0],24,v]-data[line,pair[1],24,v] for v in other]
                fitted = [panel @ np.linalg.lstsq(panel, z, rcond=None)[0] for z in y]
                terms.append((np.inner(*fitted),np.inner(*y)))
            num, den = np.sum(terms,axis=0)
            recorded = archive["conditions"][":".join(key)]["replicate_coverage"]["single-drug axes"]["fraction"]
            errors.append(abs(num/den - recorded))
            for mode in ("parallel library","12h hold"):
                d = transport.cutoff(state, mode)
                scrambled = dict(d)
                for l in c.LINES:
                    scrambled[l,pair] = np.full_like(d[l,pair], 1234567)
                train = [(l,p) for l in c.LINES for p in c.PAIRS if p != pair]
                old = library.methods(d,key,train,bins)
                new = library.methods(scrambled,key,train,bins)
                for m in old:
                    invariance.extend(np.max(abs(old[m] - new[m]),axis=1))
                rec = json.loads(Path("library.json").read_text())[mode]["conditions"][":".join(key)]
                for m, val in rec.items():
                    y = archives[mode + "/" + ":".join(key) + "/" + m]
                    scoring.append(abs(np.linalg.norm(y-state[key][-1])/np.sqrt(len(y))-val))
    hashes = {p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in ("library.json","replicates.json")}
    summary = {k:{"checks":len(xs),"max_error":float(max(xs))} for k,xs in
               (("independent_projection",errors),("protected_endpoints",invariance),("recomputed_rmse",scoring))}
    assert max(max(errors),max(invariance),max(scoring)) < 1.e-10
    Path("extensions-verification.json").write_text(json.dumps(dict(checks=summary, hashes=hashes),indent=2))
    print(summary)


if __name__=="__main__":
    run()
