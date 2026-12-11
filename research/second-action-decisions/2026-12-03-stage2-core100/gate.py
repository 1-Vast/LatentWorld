"""Test whether a predicted first-leg displacement deserves to modify the second action."""
import itertools
import json
import pickle
from collections import defaultdict

import numpy as np
from panels import Panels, dev_loss, score
from response import Potential
from run100 import OUT, splitsets, write


def refit(f, path):
    model, p = Potential(f), f.b.copy()
    for r in path:
        if r["keep"]:
            block, p = model.propose(f, r["spec"], p)
            model.accept(block)
    return model


def components(f, m, held):
    a, g = f.a, f.g
    def p(z):
        return m.predict(a, f.s[g], z[g])
    delta = f.z-f.s
    ref = p(f.s+delta[f.tr].mean(0))
    swap = delta.copy()
    swap[list(held)] = delta[list(held[::-1])]
    return [f.b, m.predict(a, f.s[g], f.z[g], shared=True)], [p(f.z)-ref, p(f.s+swap)-ref, p(f.obs)-ref]


def choose(entries):
    lambdas = [0., .1, .25, .5, 1.]
    def losses(base, rate, k):
        units = defaultdict(list)
        for f, held, b, d in entries:
            prediction = b[base]+rate*d[k]
            for g in held:
                units[g].append(dev_loss(f, g, prediction))
        return np.array([np.mean(v) for _, v in sorted(units.items())])
    ref = [losses(i, 0., 0) for i in (0, 1)]
    base = int(ref[1].mean() < ref[0].mean()-1e-12)
    bound, chosen = ref[base].mean(), 0.
    for rate in lambdas[1:]:
        good, bad = losses(base, rate, 0), losses(base, rate, 1)
        if good.mean() < min(bound, bad.mean())-1e-12 and np.mean(good<ref[base]-1e-12)>.5 and np.mean(good<bad-1e-12)>.5:
            bound, chosen = good.mean(), rate
    return base, chosen, len(ref[0])


def main():
    locks = json.loads((OUT/"lock.json").read_text())
    panels = Panels()
    records, policies, raw = [], [], {}
    cache = {}
    for (panel, fid, held), lock in zip(splitsets(panels), locks):
        units = [g for g in panels.units(panel) if g not in held]
        entries = []
        for u in itertools.combinations(units, 2):
            excluded = tuple(sorted((*held, *u)))
            if not panels.permitted(panel, excluded):
                continue
            key = (panel, excluded)
            if key not in cache:
                cache[key] = panels.fold(*key)
            f = cache[key]
            model = refit(f, lock["rounds"])
            b, d = components(f, model, u)
            entries.append((f, u, b, d))
        base, rate, used = choose(entries)
        f = panels.fold(panel, held)
        m = pickle.loads((OUT/"weights"/f"{panel}_{fid}.pkl").read_bytes())["model"]
        b, d = components(f, m, held)
        ps = dict(gated=b[base]+rate*d[0], gated_swap=b[base]+rate*d[1], anchor=b[base],
                  gated_restart=b[base]+rate*d[2])
        policies.append(dict(panel=panel, fold=fid, units=used, base=base, rate=rate))
        for g, tag, ix, y in f.groups:
            if g in held:
                for name, p in ps.items():
                    if np.isfinite(p[ix]).all():
                        key=f"{panel}_{fid}_{g}_{tag}_{name}"
                        raw[key]=p[ix]
                        records.append(dict(panel=panel, unit=int(g), name=name, **score(panel, y, p[ix])))
    np.savez_compressed(OUT/"gated_predictions.npz", **raw)
    write("gate_policy.json", policies)
    result = {}
    for panel in ("lung", "iris"):
        result[panel] = {}
        for name in ("gated", "gated_swap", "anchor", "gated_restart"):
            rs = [r for r in records if r["panel"]==panel and r["name"]==name]
            keys = [k for k in rs[0] if k not in ("unit", "name", "panel")]
            result[panel][name] = {k:float(np.mean([np.mean([r[k] for r in rs if r["unit"]==u]) for u in sorted(set(r["unit"] for r in rs))])) for k in keys}
    write("gate_summary.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
