"""Matched swaps, external validation, and the original four-mTKI menu and schedule."""
import json
from pathlib import Path

import numpy as np
import openpyxl

import rerank as rr


def group_mean(values, groups):
    return np.mean([values[groups == g].mean(0) for g in np.unique(groups)], 0).tolist()


def exposure_law():
    sheet = openpyxl.load_workbook(next(Path("raw").glob("42003*.xlsx")),
                                   read_only=True, data_only=True)["Figure 1"]
    rows = list(sheet.values)
    assert rows[85][2] == 14 and rows[89][2] == 28
    out = {}
    for col in range(3, 50, 3):
        assert rows[80][col] == "Average"
        labels = [str(v).lower() for v in rows[79][col:col+3] if v]
        assert len(labels) == 1
        drugs = labels[0].split("+")
        first, second = drugs[0], drugs[-1]
        rec = dict(n14=rows[85][col], n28=rows[89][col],
                   log_growth=float(np.log(rows[89][col] / rows[85][col])))
        out.setdefault(first, {})[second] = rec
    for first, second in out.items():
        assert set(second) == set(out) and len({v['n14'] for v in second.values()}) == 1
        for v in second.values():
            v["log_growth_minus_continue"] = v["log_growth"] - second[first]["log_growth"]
    return out


def audit(name, cfg):
    d = rr.load(name)
    f = np.load(name + "-pred.npz")
    g = f["group"]
    valid = np.isfinite(f["swap top1"][:, 0])
    methods = {}
    for term in ("direct", "predicted top1", "swap top1", "measured top1", "measured swap top1",
                 "predicted top3", "swap top3", "measured top3", "measured swap top3"):
        methods[term] = group_mean(f[term][valid], g[valid]) if valid.any() else None
    maxdiff = 0.
    same_shift = True
    seen = 0
    for tr, te in rr.folds(d):
        original = rr.fit(d, tr, te, cfg["direct"], cfg["readout"])
        changed = {**d, "y": d["y"].copy(), "middle": d["middle"].copy()}
        changed["y"][te] += np.arange(len(te))[:, None] + 1000
        changed["middle"][te] = changed["middle"][te][::-1] + 100
        alter = rr.fit(changed, tr, te, cfg["direct"], cfg["readout"])
        for key in ("common", "direct", "step", "delta", "gate", "direct_extra"):
            maxdiff = max(maxdiff, float(np.max(abs(original[key] - alter[key]))))
        up = original["step"]; base = original["direct"]
        shift = np.arange(len(te))[:, None] + 11.
        for depth in (3, 6):
            a = rr.ranking(base, up, original["gate"], cfg["gain"], depth)
            b = rr.ranking(base + shift, up + shift, original["gate"], cfg["gain"], depth)
            same_shift &= np.array_equal(a, b)
        seen += len(te)
    assert maxdiff == 0 and same_shift
    return dict(rows=seen, legal=int(valid.sum()), legal_fraction=float(valid.mean()),
                legal_backgrounds=len(np.unique(g[valid])), legal_scores=methods,
                heldout_fn_labels_and_midpoint_replaced_max_openloop_change=maxdiff,
                positive_common_offset_order_invariant=bool(same_shift))


def pooled_control(d, cfg):
    """Allow cross-protocol sharing when each first drug has just one train background."""
    allv = {}
    for tr, te in rr.folds(d):
        s = d["stage"]; x = d["start"]; u = d["middle"] - x; y = d["y"]
        st = s[tr]; se = s[te]
        scores = {}
        def anchor(v, j):
            return .5 * rr.stage(v, s, tr, j) + .5 * v[tr].mean(0)
        yt = rr.norm(y[tr] - anchor(y, st)); mt = anchor(u, st); me = anchor(u, se)
        w = rr.ridge(x[tr], x[te], st, se, *cfg["direct"])
        wt = rr.ridge(x[tr], x[tr], st, st, *cfg["direct"])
        base = anchor(y, se) + w @ yt
        state = me + w @ (u[tr] - mt)
        residual = yt - wt @ yt
        for key, step in (("predicted", state), ("measured", u[te])):
            reader = (rr.ridge(u[tr], step, st, se, *cfg["readout"])
                      - rr.ridge(u[tr], me, st, se, *cfg["readout"]))
            scores[key] = base + cfg["gain"] * reader @ residual
        scores["direct"] = base
        features = np.column_stack((x, u))
        scores["full_measured_direct"] = anchor(y, se) + rr.ridge(
            features[tr], features[te], st, se, *cfg["direct"]) @ yt
        for key, score in scores.items():
            inds = np.argsort(-score, axis=1, kind="stable")
            allv.setdefault(key, []).append(rr.measure(inds, y[te]))
    return {k:np.concatenate(v).mean(0).tolist() for k,v in allv.items()}


if __name__ == "__main__":
    cfg = json.loads(Path("frozen.json").read_text())
    d = rr.load("sarcoma")
    np.savez_compressed("sarcoma-mtki.npz", **{**d, "y":d["y"][:,:4], "actions":d["actions"][:4]})
    rr.run("sarcoma-mtki", cfg)
    panels = ("CHLA", "A673", "sarcoma", "lymphoma", "sarcoma-mtki")
    evidence = {n:audit(n,cfg) for n in panels}
    compact = rr.load("sarcoma-mtki")
    evidence["pooled_four_mtki"] = pooled_control(compact, cfg)
    evidence["four_mtki_winners"] = {g:{stage:compact["actions"][np.argmax(y)]
        for stage,y in zip(compact["stage"][compact["group"]==g],compact["y"][compact["group"]==g])}
        for g in np.unique(compact["group"])}
    d = rr.load("lymphoma")
    win,n = np.unique(d["actions"][d["y"].argmax(1)], return_counts=True)
    evidence["lymphoma_observed_optimum_counts"] = {str(k):int(v) for k,v in zip(win,n)}
    evidence["sarcoma_14_plus_14_days"] = exposure_law()
    Path("audit.json").write_text(json.dumps(evidence,indent=2))
