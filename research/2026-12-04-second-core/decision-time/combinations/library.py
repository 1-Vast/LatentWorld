"""Shrink a direct prediction onto the directions occupied by known treatments."""
from pathlib import Path
import json
import numpy as np
import combinations as c
import transport
from replicates import basis, samples


def methods(D, k, train, bins):
    line, pair = k
    base, f = c.inputs(D, k)
    coef = c.fit("direct", D, train, 12., .1)
    direct = c.predict("direct", D, k, 12., coef)[0] - base[-1]
    mono = [D[line, a][-1] for a in pair]
    def library(context):
        keys = [j for j in train if j[0] == context]
        return [D[j][-1] - c.inputs(D, j)[0][-1] for j in keys], keys
    lib, keys = library(line)
    alt, _ = library(next(l for l in c.LINES if l != line))
    assert keys and all(j[1] != pair for j in train)
    distance = [np.mean((c.inputs(D, j)[1][-2] - f[-2])**2) for j in keys]
    perm = np.arange(len(direct))
    rng = np.random.default_rng(193)
    for idx in bins[line]:
        perm[idx] = rng.permutation(idx)

    def projection(axes):
        q = basis(axes)
        return q @ (q.T @ direct)

    alternatives = {
        "global shrink": np.zeros_like(direct),
        "mean library": np.mean(lib, axis=0),
        "nearest library": lib[int(np.argmin(distance))],
        "mono projection": projection(mono),
        "joint projection": projection(mono + lib),
        "wrong background projection": projection(mono + alt),
        "permuted library projection": projection(mono + [x[perm] for x in lib]),
    }
    return {name: np.stack([base[-1] + direct + w*(v - direct) for w in (0., .5, 1.)])
            for name, v in alternatives.items()}


def evaluate(D, bins):
    keys = [(line,p) for line in c.LINES for p in c.PAIRS]
    scores, coefs, predictions = {}, {}, {}
    for pair in c.PAIRS:
        vs = [j for j in keys if j[1] != pair]
        valid = {}
        for j in vs:
            inner = [z for z in vs if z[1] != j[1]]
            for method, pred in methods(D,j,inner,bins).items():
                valid.setdefault(method,[]).append([c.rmse(v-D[j][-1]) for v in pred])
        coefs[pair] = {m:int(np.argmin(np.mean(e,axis=0))) for m,e in valid.items()}
        for k in keys:
            if k[1] != pair:
                continue
            tag = ":".join(k)
            for m,preds in methods(D,k,vs,bins).items():
                for name, vec in ((m,preds[coefs[pair][m]]),("direct",preds[0])):
                    predictions[tag + "/" + name] = vec
                    scores.setdefault(tag,{})[name] = c.rmse(vec-D[k][-1])
    means = {m: np.mean([v[m] for v in scores.values()]) for m in next(iter(scores.values()))}
    return dict(means=means, conditions=scores, selected_index=coefs), predictions


def run():
    D, genes, _ = c.load()
    raw = samples(genes)
    bins = {l:np.array_split(np.argsort(np.mean([raw[l,"DMSO",0,r] for r in "ABC"],axis=0)),10) for l in c.LINES}
    results, arrays = {}, {}
    for mode in ("parallel library","12h hold"):
        res, preds = evaluate(transport.cutoff(D,mode), bins)
        results[mode] = res
        arrays.update({mode + "/" + k:v for k,v in preds.items()})
    Path("library.json").write_text(json.dumps(results,indent=2))
    np.savez_compressed("library-results.npz",**arrays)
    print(json.dumps({k:v["means"] for k,v in results.items()},indent=2))


if __name__=="__main__":
    run()
