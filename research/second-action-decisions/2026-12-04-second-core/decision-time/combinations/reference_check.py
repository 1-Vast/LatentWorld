"""Score a library from two RNA repeats against combinations in the third repeat."""
import json
from pathlib import Path
import numpy as np
import combinations as c
import replicates
import transport


def state_from(raw, repeats):
    D = {}
    for line in c.LINES:
        for drug in ("T","M","W",*c.PAIRS):
            rows = []
            for t in c.HOURS:
                diff = [raw[line,drug,int(t),r] - raw[line,"DMSO",int(t),r] for r in repeats]
                rows.append(np.mean(diff,axis=0))
            D[line, drug] = np.stack(rows)
            D[line, drug][0] = 0.
    return D


def candidates(D, k, tr, perm):
    b, phi = c.inputs(D, k)
    fit = c.fit("direct", D, tr, 12., .1)
    direct = c.predict("direct",D,k,12.,fit)[0] - b[-1]
    rna = {j:D[j][-1]-c.inputs(D,j)[0][-1] for j in tr}
    same = np.mean([v for j,v in rna.items() if j[0]==k[0]],axis=0)
    other = np.mean([v for j,v in rna.items() if j[0]!=k[0]],axis=0)
    res = {}
    for m, vec in (("own reference",same),("other background",other),("shuffled reference",same[perm[k[0]]] )):
        res[m] = [b[-1]+direct+w*(vec-direct) for w in (0.,.5,1.)]
    return res


def run():
    _, genes, _ = c.load()
    raw = replicates.samples(genes)
    keys = [(l,p) for l in c.LINES for p in c.PAIRS]
    rows = []
    for rep in "ABC":
        others = [s for s in "ABC" if s != rep]
        target = state_from(raw,rep)
        reference = state_from(raw,others)
        perm = {}
        for l in c.LINES:
            ix = np.arange(len(genes))
            rng = np.random.default_rng(193)
            for grp in np.array_split(np.argsort(np.mean([raw[l,"DMSO",0,s] for s in others],axis=0)),10):
                ix[grp] = rng.permutation(grp)
            perm[l] = ix
        for mode in ("parallel library","12h hold"):
            d = transport.cutoff(reference,mode)
            for p in c.PAIRS:
                tr = [j for j in keys if j[1] != p]
                dev = {}
                for j in tr:
                    inner = [q for q in tr if q[1] != j[1]]
                    for m,v in candidates(d,j,inner,perm).items():
                        dev.setdefault(m,[]).append([c.rmse(z-reference[j][-1]) for z in v])
                choice = {m:np.argmin(np.mean(v,axis=0)) for m,v in dev.items()}
                for k in (q for q in keys if q[1] == p):
                    allpred = candidates(d,k,tr,perm)
                    err = {"direct":c.rmse(allpred["own reference"][0]-target[k][-1])}
                    err.update({m:c.rmse(arr[choice[m]]-target[k][-1]) for m,arr in allpred.items()})
                    rows.append(dict(repeat=rep,mode=mode,condition=":".join(k),scores=err))
    means = {mode:{m:np.mean([row["scores"][m] for row in rows if row["mode"]==mode])
                   for m in rows[0]["scores"]} for mode in ("parallel library","12h hold")}
    Path("reference-check.json").write_text(json.dumps(dict(means=means,rows=rows),indent=2))
    print(means)


if __name__ == "__main__":
    run()
