"""Replay the held-out clone endpoints and all 30 development choices from archived arrays."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys

import numpy as np


PANEL_SHA = "853f3eab60a2a0f1fed28ef7529335fb4d5542f86e5a132fcb27fbe7adfa5719"
DATA = Path("/root/autodl-tmp/lcw_stage3_evidence_20261202c/inputs/eval-panel.npz")
PRIOR = Path("/root/autodl-tmp/lcw_response_memory_20261202/clones-final")


def read(path):
    return json.loads(path.read_bytes())


def gap(pair):
    return pair[:, 0] - pair[:, 1]


def error(prediction, truth):
    return np.linalg.norm(prediction - truth, axis=-1) / np.sqrt(truth.shape[-1])


def check(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=2e-10, rtol=0, equal_nan=True)


def location(x):
    point = x.mean(0)
    for _ in range(256):
        distances = np.maximum(np.linalg.norm(x-point, axis=1), 1e-10)
        weights = (1 / distances) / (1 / distances).sum()
        new = weights @ x
        if np.max(np.abs(new - point)) < 1e-9:
            return new
        point = new
    return point


def primal_ridge(x, y, q):
    mean = x.mean(0)
    scale = np.maximum(.05, x.std(0))
    z = (x - mean) / scale
    w = np.linalg.solve(z.T @ z + 4*x.shape[1]*np.eye(x.shape[1]), z.T @ (y-y.mean(0)))
    return y.mean(0) + ((q-mean)/scale) @ w


def swap_errors(predictions, truth):
    n = len(truth)
    assert n >= 2
    errors = error(predictions, truth[:, None])
    return errors[~np.eye(n, dtype=bool)].reshape(n, n-1).mean(1)


class Replay:
    """Independent vectorized execution of the serialized operator on both arms."""
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            self.w = dict(data)
        self.c = json.loads(str(self.w["config"]))

    def encode(self, x, stage):
        w = self.w
        return ((x - w["reference"][stage]) / w["scale"]) @ w["basis"] / w["latent_scale"]

    def advance(self, z, stage, duration):
        w, c = self.w, self.c
        arm = np.array([-1., 1.])[:, None]
        v = z * (1 + c["soft_clip"]*(z/w["typical"])**2)**(-.5)
        arm_v = c["arm_feature"] * arm * v
        time = c["stage_feature"] * stage
        horizon = c["horizon_feature"] * (duration - 1)
        blocks = [v, arm_v, time*v, time*arm_v, horizon*v, horizon*arm_v]
        if c["curvature"]:
            curve = c["curvature"] * v * abs(v) / w["typical"]
            blocks.extend((curve, arm*curve))
        update = np.concatenate(blocks, axis=-1) @ w["weight"]
        return c["gain"] * w["tail"] * (update + c["carry"]*z)

    def decode(self, z, stage):
        w = self.w
        return w["reference"][stage] + ((z*w["latent_scale"]) @ w["basis"].T)*w["scale"]


def folds_for(ids, mid, end):
    folds = np.full(len(ids), -1)
    for flags in ((True, False), (False, True), (True, True)):
        rows = np.flatnonzero((mid == flags[0]) & (end == flags[1]))
        key = lambda j: sha256(("v4-outer/"+str(ids[j])).encode()).hexdigest()
        for pos, row in enumerate(sorted(rows, key=key)):
            folds[row] = pos % 5
    assert (folds >= 0).all() and len(set(ids)) == len(ids)
    return folds


def verify(args):
    base = Path(__file__).resolve().parent / "clone"
    sys.path.insert(0, str(base))
    from world import Config, World

    checksum = sha256(args.data.read_bytes()).hexdigest()
    scores = read(args.run/"scores.json")
    assert checksum == PANEL_SHA == scores["source_sha256"]
    for file, key in (("world.py", "world_script_sha256"), ("study.py", "train_script_sha256")):
        assert sha256((base/file).read_bytes()).hexdigest() == scores[key]
    with np.load(args.data, allow_pickle=False) as data:
        cnt = data["count"]
        m = np.min(cnt[:, 1:3], axis=1) > 0
        e = np.min(cnt[:, 3:5], axis=1) > 0
        ok = (cnt[:, 0] > 0) & (m | e)
        ids, x = data["clone"][ok], data["x"][ok].astype(float)
        mid, end, genes, arms = m[ok], e[ok], data["gene"], data["arms"]
    panel_record_path = args.data.with_suffix(".json")
    assert sha256(panel_record_path.read_bytes()).hexdigest() == "7916b670c470df9bd4d465c628b7355b665e66d427d5869db84469c23d0365cb"
    panel_record = read(panel_record_path)
    assert panel_record["paired"] == len(ids) and panel_record["selection_clones"] == 2079
    which = folds_for(ids, mid, end)
    assert scores["unit_counts"] == dict(start=len(ids), d4=int(mid.sum()), d6=int(end.sum()),
                                          complete=int((mid & end).sum())) == dict(start=143, d4=114, d6=44, complete=15)
    frozen, full_log = read(args.run/"frozen.json"), read(args.run/"iterations.json")
    per_fold, unit_checks = [], []
    active = {"open": np.zeros(30, int), "direct": np.zeros(30, int)}
    accepted = {k: np.zeros(30, int) for k in active}
    max_replay = 0.
    proposals = []
    for fold in range(5):
        f = str(fold)
        sub = args.run/f"fold{fold}"
        test = which == fold
        train = ~test
        dev = which == (fold+1)%5
        test4, test6 = test & mid, test & end
        studies = {}
        for route in ("open", "direct"):
            dev_y = gap(x[dev & end, 3:5])
            final_config = asdict(Config())
            trace = read(sub/f"{route}-trace.json")
            assert len(trace) == 30 and full_log[f][route] == trace
            proposed = []
            with np.load(sub/f"{route}-development.npz", allow_pickle=False) as d:
                np.testing.assert_array_equal(d["training_id"], ids[train & ~dev])
                np.testing.assert_array_equal(d["id"], ids[dev & end])
                check(d["truth"], dev_y)
                parent = d["v0"]
                for n, t in enumerate(trace, 1):
                    assert t["round"] == n
                    q = d[f"r{n:02d}"]
                    assert q.shape == parent.shape == dev_y.shape
                    movement = np.max(abs(q-parent))
                    a, b = error(q, dev_y).mean(), error(parent, dev_y).mean()
                    assert movement > 1e-12
                    check((movement, a, b), (t["change"], t["proposal"], t["parent"]))
                    assert bool(a < b-1e-12) == t["accepted"]
                    assert final_config[t["key"]] != t["value"]
                    proposed.append((t["key"], t["value"]))
                    active[route][n-1] += 1
                    if t["accepted"]:
                        accepted[route][n-1] += 1
                        final_config[t["key"]] = t["value"]
                        parent = q
            proposals.append(proposed)
            studies[route] = Replay(sub/f"{route}.npz")
            assert final_config == frozen[f][route] == studies[route].c
        w, direct = studies["open"], studies["direct"]
        with np.load(sub/"held.npz", allow_pickle=False) as saved, np.load(args.previous/f"fold{fold}"/"test.npz",allow_pickle=False) as old:
            a = dict(saved)
            for key, v in (("ids4", ids[test4]), ("ids", ids[test6]), ("genes", genes), ("training_ids", ids[train]),
                           ("has_middle", mid[test6])):
                np.testing.assert_array_equal(a[key], v)
            for model in (w, direct):
                np.testing.assert_array_equal(model.w["genes"], genes)
                np.testing.assert_array_equal(model.w["arms"], arms)
            y4, y6 = gap(x[test4, 1:3]), gap(x[test6, 3:5])
            check(a["truth4"], y4)
            check(a["truth"], y6)
            check(a["rna6"], x[test6, 3:5])
            check(a["origin"], x[test6, 0])
            train_y = gap(x[train & end, 3:5])
            check(a["mean"], np.broadcast_to(train_y.mean(0), y6.shape))
            check(a["geomed"], np.broadcast_to(location(train_y), y6.shape))
            check(a["mean4"], np.broadcast_to(gap(x[train & mid, 1:3]).mean(0), y4.shape))
            check(a["ref4"], np.broadcast_to(w.w["reference"][1,0]-w.w["reference"][1,1], y4.shape))
            for model in (w, direct):
                alpha = model.c["robust"]
                def blended(v):
                    return (1-alpha)*v.mean(0) + alpha*location(v)
                for stage, flag, columns in ((1,mid,slice(1,3)), (2,end,slice(3,5))):
                    reference = model.w["reference"][stage]
                    values = x[train & flag, columns]
                    check(reference.mean(0), blended(values.mean(1)))
                    check(reference[0]-reference[1], blended(gap(values)))
                check(model.w["reference"][0,0], blended(x[train,0]))
            check(a["ridge"], primal_ridge(x[train & end, 0], train_y, x[test6, 0]))
            h = mid[test6]
            complete = train & mid & end
            check(a["teacher"][h], primal_ridge(gap(x[complete, 1:3]), gap(x[complete, 3:5]), gap(x[test6][h, 1:3])))
            assert np.isnan(a["teacher"][~h]).all() and np.isnan(a["observed"][~h]).all()
            np.testing.assert_array_equal(old["ids"], ids[test6])
            for key in ("open", "direct"):
                check(a["previous_" + key], old[key])
            z = w.encode(x[test6, 0, None, :], 0)
            middle = w.advance(z, 0, 1)
            open_rna = w.decode(w.advance(middle, 1, 1), 2)
            direct_rna = direct.decode(direct.advance(direct.encode(x[test6, 0, None, :], 0), 0, 2), 2)
            def finish(state):
                return w.decode(w.advance(state, 1, 1), 2)
            swapped = finish(z[:, None] + (middle-z)[None])
            copied = finish(np.broadcast_to(middle, (len(z), *middle.shape)))
            refs = np.broadcast_to(w.w["reference"][2], open_rna.shape)
            errs = {}
            checks = {"open":gap(open_rna), "direct":gap(direct_rna), "branch_open":open_rna, "branch_direct":direct_rna,
                      "direct_same":gap(w.decode(w.advance(z, 0, 2), 2)), "reference":gap(refs), "branch_reference":refs,
                      "no_first_update":gap(finish(z)), "swapped_updates":swapped[:,:,0]-swapped[:,:,1],
                      "swapped_mid":copied[:,:,0]-copied[:,:,1], "first":gap(w.decode(w.advance(w.encode(x[test4, 0, None, :], 0), 0, 1), 1))}
            for name, pred in checks.items():
                max_replay = max(max_replay, float(np.max(abs(pred-a[name]))))
                check(pred, a[name])
            if fold == 0 and args.example_dir is not None:
                target = args.example_dir
                target.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(sub/"open.npz",target/"weights.npz")
                source_rna = x[test6, 0][:1]
                np.savez_compressed(target/"origin.npz",origin=source_rna,genes=genes,clone_id=ids[test6][:1])
                deployed = World.load(target/"weights.npz")
                first = [deployed.rollout(source_rna,arm,(48,),genes) for arm in range(2)]
                final = [deployed.rollout(source_rna,arm,(48,48),genes) for arm in range(2)]
                check(np.stack(final, axis=1), open_rna[:1])
                check(np.stack(first, axis=1), w.decode(middle[:1],1))
                np.savez_compressed(target/"expected.npz",d4=np.stack(first,axis=1),d6=np.stack(final,axis=1),arms=arms,genes=genes)
            check(a["observed"][h], gap(finish(w.encode(x[test6][h, 1:3], 1))))
            for key in ("open","v0","direct","direct_same","reference","ridge","geomed","mean","previous_open","previous_direct","no_first_update"):
                errs[key] = error(a[key], y6)
            for key in ("open","direct","mean","geomed","reference"):
                errs["branch_"+key] = error(a["branch_"+key],x[test6,3:5]).mean(1)
            for key in ("open","reference","observed","teacher"):
                errs[key+"_complete"] = error(a[key][h], y6[h])
            for key, feature in (("mid","first"), ("mid_ref","ref4"), ("mid_mean","mean4")):
                errs[key] = error(a[feature], y4)
            errs["mid_swap"] = swap_errors(a["first"][None,:,:], y4)
            errs["swap_update"] = swap_errors(checks["swapped_updates"], y6)
            errs["swap_whole"] = swap_errors(checks["swapped_mid"], y6)
            assert scores["by_fold"][fold].keys() == errs.keys()
            for key, values in errs.items():
                check(values.mean(), scores["by_fold"][fold][key])
            per_fold.append(errs)
            unit_checks.extend(dict(id=str(i), fold=fold, own=float(o), direct=float(d), swap=float(s), geometric_median=float(g))
                               for i,o,d,s,g in zip(ids[test6],errs["open"],errs["direct"],errs["swap_update"],errs["geomed"]))
    assert all(p == proposals[0] for p in proposals)
    pooled = {k:np.concatenate([v[k] for v in per_fold]) for k in per_fold[0]}
    assert scores["means"].keys() == pooled.keys()
    for k,v in pooled.items():
        check(v.mean(), scores["means"][k])
    for name, result in scores["paired"].items():
        left, right = name.split("-") if "-" in name else ("open", name)
        delta = pooled[left] - pooled[right]
        assert result["n"] == len(delta) and result["wins"] == int((delta < -1e-10).sum())
        check(delta.mean(), result["difference"])
        indices = np.random.default_rng(7262).integers(len(delta), size=(5000,len(delta)))
        check(np.percentile(delta[indices].mean(1),[2.5,97.5]), result["ci95"])
    return dict(data_sha256=checksum, active_comparisons=sum(int(v.sum()) for v in active.values()),
                gene_panel_selection=panel_record,
                accepted={k:v.tolist() for k,v in accepted.items()}, max_array_replay_error=max_replay,
                fold_metrics=len(pooled)*5, whole_study_metrics=len(pooled), paired_comparisons=len(scores["paired"]),
                units=unit_checks)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--previous", type=Path, default=PRIOR)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--example-dir", type=Path, help="Export one verified held D2 input, fold weights and expected forecasts.")
    args = p.parse_args()
    result = verify(args)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n",encoding="utf8")
    print({k:v for k,v in result.items() if k not in ("units","accepted")})
