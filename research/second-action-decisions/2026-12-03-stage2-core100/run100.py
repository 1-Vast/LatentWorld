"""Lock all nested trajectories before accessing outer scores; archive fit objects remotely."""
import argparse
import hashlib
import itertools
import json
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np
from panels import Panels, LUNG, dev_loss, score
from response import Potential, SPECS

OUT = Path("results")
OUT.mkdir(exist_ok=True)


def write(name, obj):
    (OUT/name).write_text(json.dumps(obj, allow_nan=False, indent=2)+"\n")


def setup(panels, panel, excluded):
    f = panels.fold(panel, excluded)
    return f, Potential(f), f.b.copy()


def splitsets(panels):
    for panel in ("lung", "iris"):
        units = panels.units(panel)
        for fid, held in enumerate(itertools.combinations(units, 2)):
            yield panel, fid, held


def develop(panels):
    records = []
    folds = {}
    for panel, fid, held in splitsets(panels):
        valid = [g for g in panels.units(panel) if g not in held and panels.permitted(panel, [*held, g])]
        members = []
        for g in valid:
            key = (panel, tuple(sorted([*held, g])))
            if key not in folds:
                folds[key] = panels.fold(*key)
            f = folds[key]
            members.append([g, f, Potential(f), f.b.copy()])
        loss = float(np.mean([dev_loss(f, g, p) for g, f, _, p in members]))
        initial = loss
        rounds = []
        for k, spec in enumerate(SPECS):
            def candidate(spec):
                out = [m.propose(f, spec, p) for g, f, m, p in members]
                magnitude = max(float(np.max(abs(q-p))) for (_, q), (_, _, _, p) in zip(out, members))
                return out, magnitude
            tried, magnitude = candidate(spec)
            fallback = magnitude <= 1e-11
            if fallback:
                spec = ("shrink", spec[1], spec[2])
                tried, magnitude = candidate(spec)
            new = float(np.mean([dev_loss(f, g, q) for (g, f, _, _), (_, q) in zip(members, tried)]))
            accepted = new < loss-1e-12
            rounds.append(dict(round=k+1, spec=spec, fallback=fallback, magnitude=magnitude, before=loss, proposed=new, keep=accepted))
            if accepted:
                for entry, (proposal, q) in zip(members, tried):
                    entry[2].accept(proposal)
                    entry[3] = q
                loss = new
        records.append(dict(panel=panel, fold=fid, held=list(map(int, held)), inner=list(map(int, valid)),
                            initial=initial, final=loss, rounds=rounds))
        print(panel, fid, len(valid), round(initial, 5), round(loss, 5), flush=True)
    write("lock.json", records)
    print("LOCK", hashlib.sha256((OUT/"lock.json").read_bytes()).hexdigest())


def evaluate(panels, digest):
    assert hashlib.sha256((OUT/"lock.json").read_bytes()).hexdigest() == digest
    locks = json.loads((OUT/"lock.json").read_text())
    archive = {}
    rows = []
    prior = np.load(LUNG/"results/predictions.npz")
    (OUT/"weights").mkdir(exist_ok=True)
    for (panel, fid, held), lock in zip(splitsets(panels), locks):
        assert list(held) == lock["held"] and panel == lock["panel"]
        f, model, p = setup(panels, panel, held)
        for r in lock["rounds"]:
            if r["keep"]:
                prop, p = model.propose(f, r["spec"], p)
                model.accept(prop)
        a, g = f.a, f.g
        pred = lambda z: model.predict(a, f.s[g], z[g])
        assert np.allclose(p, pred(f.z))
        delta = f.z-f.s
        swapped = f.z.copy()
        swapped[list(held)] = f.s[list(held)] + delta[list(held[::-1])]
        z_anchor = np.broadcast_to(model.center[4:8], f.z.shape)
        values = dict(open=p, swapped=pred(swapped), restart=pred(f.obs), direct=f.direct, common=f.b, zero=np.zeros_like(p),
                      shared=model.predict(a, f.s[g], f.z[g], shared=True), fixed_mid=pred(z_anchor))
        with (OUT/"weights"/f"{panel}_{fid}.pkl").open("wb") as fh:
            pickle.dump(dict(model=model, encoder=f.encoder, train=f.tr, held=held), fh)
        for u, tag, idx, y in f.groups:
            if u not in held:
                continue
            key = f"{panel}_{fid}_{u}_{tag}"
            archive[key+"_true"] = y
            samples = {name: val[idx] for name, val in values.items() if np.isfinite(val[idx]).all()}
            if panel == "lung":
                pk = f"primary_{fid}_g{u}_{tag}_"
                assert np.allclose(y[:, 0], prior[pk+"utility"])
                samples["old"] = prior[pk+"open"][:, None]
                samples["old_direct"] = prior[pk+"direct"][:, None]
            for name, value in samples.items():
                archive[key+"_"+name] = value
                rows.append(dict(panel=panel, fold=fid, unit=int(u), group=tag, name=name, key=key, **score(panel, y, value)))
    np.savez_compressed(OUT/"predictions.npz", **archive)
    write("scores.json", rows)
    summary = dict(lock_sha256=digest, panels={})
    for panel in ("iris", "lung"):
        rr = [r for r in rows if r["panel"] == panel]
        metrics = ["hit", "regret", "pair", "rmse"] if panel == "lung" else ["rmse", "endpoint"]
        by = {}
        for name in sorted(set(r["name"] for r in rr)):
            per = {}
            for u in sorted(set(r["unit"] for r in rr if r["name"] == name)):
                subset = [r for r in rr if r["name"] == name and r["unit"] == u]
                per[u] = {m: float(np.mean([r[m] for r in subset])) for m in metrics}
            by[name] = dict(mean={m: float(np.mean([v[m] for v in per.values()])) for m in metrics}, units=per)
        ls = [l for l in locks if l["panel"] == panel]
        accepted = defaultdict(int)
        fallback = sum(r["fallback"] for l in ls for r in l["rounds"])
        for l in ls:
            for r in l["rounds"]:
                if r["keep"]:
                    accepted[r["spec"][0]] += 1
        summary["panels"][panel] = dict(results=by, accepted=dict(accepted), fallback=fallback,
            effective=sum(r["magnitude"]>1e-11 for l in ls for r in l["rounds"]),
            accepted_range=[min(sum(r["keep"] for r in l["rounds"]) for l in ls), max(sum(r["keep"] for r in l["rounds"]) for l in ls)],
            dev_before=float(np.mean([l["initial"] for l in ls])), dev_after=float(np.mean([l["final"] for l in ls])))
    write("summary.json", summary)
    for panel, entry in summary["panels"].items():
        print(panel, {k: v["mean"] for k, v in entry["results"].items()}, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("dev", "test"))
    ap.add_argument("--lock")
    args = ap.parse_args()
    data = Panels()
    if args.mode == "dev":
        develop(data)
    else:
        evaluate(data, args.lock)
