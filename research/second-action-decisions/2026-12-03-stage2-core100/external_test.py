"""Two external checks with the previously locked search paths."""
import csv
import hashlib
import itertools
import json
import pickle
from collections import defaultdict
from types import SimpleNamespace

import numpy as np
from scipy import sparse
from panels import HISTORY, LUNG, Panels, ridge, score
from response import Potential
from run100 import OUT, write
from sheets import rows


def fitted(f, paths, dest):
    result = []
    for path in paths:
        model, p = Potential(f), f.b.copy()
        for r in path["rounds"]:
            if r["keep"]:
                prop, p = model.propose(f, r["spec"], p)
                model.accept(prop)
        result.append(model)
    dest.write_bytes(pickle.dumps(result))
    return result


def lung_external(data, paths, folder):
    f = data.fold("lung", [])
    ensemble = fitted(f, paths, folder/"lung.pkl")
    shared = np.mean([m.predict(f.a, f.s[f.g], f.z[f.g], shared=True) for m in ensemble], 0)[:len(data.actions), 0]
    new = defaultdict(lambda: defaultdict(list))
    for r in list(rows(LUNG/"raw/dtp2.xlsx"))[2:]:
        if len(r) < 9 or r[0] in data.lines or str(r[4]).lower() != "sequential":
            continue
        action = (str(r[1]).strip(), r[2])
        if action not in data.actions or not all(isinstance(r[j], (int, float)) for j in (5, 6, 7)) or r[5] <= 0:
            continue
        new[r[0], r[5], r[7]][data.actions.index(action)].append(1-r[6]/r[5])
    scores, arrays = [], {}
    for (line, c1, c2), obs in new.items():
        if len(obs) < 2:
            continue
        ids = np.array(sorted(obs))
        y = np.array([np.median(obs[a]) for a in ids])[:, None]
        choices = dict(shared=shared[ids], common=f.b[ids, 0], zero=shared[ids]*0)
        key = str(len(scores))
        arrays[key+"_y"] = y
        arrays[key+"_ids"] = ids
        scores.append(dict(line=line, controls=[c1, c2], n=len(ids), results={k: score("lung", y, v[:, None]) for k, v in choices.items()}))
        for k, v in choices.items():
            arrays[key+"_"+k] = v
    np.savez_compressed(folder/"lung.npz", **arrays)
    return dict(groups=scores, means={k: {m:np.mean([s["results"][k][m] for s in scores]) for m in scores[0]["results"][k]} for k in scores[0]["results"]})


def clone_data(x, y0, y1, tr):
    n = len(x)
    a = np.zeros((2*n, 6)); a[::2, 0] = 1
    z = (x-x[tr].mean(0))@np.linalg.svd(x[tr]-x[tr].mean(0), full_matrices=False)[2][:4].T
    z /= np.maximum(z[tr].std(0), .03)
    i, j = 2*tr, 2*tr+1
    base = np.tile(np.stack((y0[tr].mean(0), y1[tr].mean(0))), (n, 1))
    return SimpleNamespace(a=a, z=z, s=np.zeros_like(z), mono=None, tr=tr, g=np.repeat(np.arange(n), 2),
                           b=base, i=i, j=j, w=np.ones(len(i)), dy=y0[tr]-y1[tr])


def wm_external(paths, folder, policies=None):
    with (HISTORY/"wm989_groups.tsv").open() as h:
        rows = list(csv.DictReader(h, delimiter="\t"))
    mat = sparse.load_npz(HISTORY/"wm989_counts.npz").tocsr()
    mat = (sparse.diags(1e4/np.asarray(mat.sum(1)).ravel()) @ mat).tocsr()
    mat.data = np.log1p(mat.data)
    routes = json.loads((HISTORY/"wm989_routes.json").read_text())
    lookup = defaultdict(dict)
    for i, row in enumerate(rows):
        if int(row["n"]) >= 2:
            lookup[row["library"]][row["clone"]] = i
    report, archive = [], {}
    for first, arms in routes.items():
        for left, right in itertools.combinations(arms, 2):
            sets = [lookup[u] for u in (first, left, right)]
            clones = sorted(set.intersection(*(set(s) for s in sets)), key=lambda c:hashlib.sha256(c.encode()).digest())
            n = len(clones)
            if n < 6:
                continue
            x, y0, y1 = [mat[[t[c] for c in clones]] for t in sets]
            scores = defaultdict(list)
            for fi, he in enumerate(np.array_split(np.arange(n), 3)):
                tr = np.setdiff1d(np.arange(n), he)
                genes = np.argsort(-np.asarray((y0[tr]+y1[tr]).mean(0)).ravel(), kind="stable")[:64]
                f = clone_data(*(m[:, genes].toarray() for m in (x, y0, y1)), tr)
                key = f"wm{len(report)}_{fi}"
                ens = fitted(f, paths, folder/(key+".pkl"))
                swap = f.z.copy(); swap[he] = f.z[np.roll(he, 1)]
                def pred(z, shared=False):
                    return np.mean([m.predict(f.a, f.s[f.g], z[f.g], shared=shared) for m in ens], axis=0)
                truth = (y0[he][:, genes]-y1[he][:, genes]).toarray()
                archive[key+"_truth"] = truth
                archive[key+"_genes"] = genes
                archive[key+"_clone"] = np.array([clones[k] for k in he])
                baseline = dict(restart=pred(f.z), swapped=pred(swap), shared=pred(f.z, True), common=f.b, zero=0*f.b)
                source = x[:,genes].toarray()
                change = (y0[tr][:,genes]-y1[tr][:,genes]).toarray()
                xc, yc = source[tr].mean(0), change.mean(0)
                direct = yc+(source-xc)@ridge(source[tr]-xc, change-yc)
                direct_p = np.zeros_like(f.b)
                direct_p[::2] = direct
                baseline["direct"] = direct_p
                if policies is not None:
                    ref = np.broadcast_to(f.z[f.tr].mean(0), f.z.shape)
                    def controlled(z, local):
                        terms = []
                        for m, choice in zip(ens, policies):
                            base = f.b if local or not choice["base"] else m.predict(f.a, f.s[f.g], z[f.g], shared=True)
                            correction = m.predict(f.a, f.s[f.g], z[f.g])-m.predict(f.a, f.s[f.g], ref[f.g])
                            terms.append(base+choice["rate"]*correction)
                        return np.mean(terms,0)
                    baseline.update(gated=controlled(f.z,False), gated_swap=controlled(swap,False),
                                    local_gated=controlled(f.z,True), local_gated_swap=controlled(swap,True))
                for name, p in baseline.items():
                    diff = p[2*he]-p[2*he+1]
                    archive[key+"_"+name] = diff
                    scores[name].extend(np.sqrt(np.mean((diff-truth)**2, axis=1)).tolist())
            report.append(dict(path=[first,left,right], n=n, means={k:np.mean(v) for k,v in scores.items()}))
    np.savez_compressed(folder/"wm989.npz", **archive)
    return dict(paths=report, means={k:float(np.mean([r["means"][k] for r in report])) for k in report[0]["means"]})


if __name__ == "__main__":
    folder = OUT/"external"
    folder.mkdir(exist_ok=True)
    locks = json.loads((OUT/"lock.json").read_text())
    d = Panels()
    lung = lung_external(d, [q for q in locks if q["panel"] == "lung"], folder)
    policyfile = OUT/"gate_policy.json"
    policies = [q for q in json.loads(policyfile.read_text()) if q["panel"]=="iris"] if policyfile.exists() else None
    wm = wm_external([q for q in locks if q["panel"] == "iris"], folder, policies)
    write("external_summary.json", dict(lung=lung, wm989=wm))
    print(lung["means"], wm["means"])
