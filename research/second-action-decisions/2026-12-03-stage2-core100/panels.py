"""Map two published panels to actual within-prefix comparisons."""
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from panel import encode, load, ridge
from sheets import rows
from study import Fold, read
from test_actions import metrics, pairs, panelmean

LUNG = Path("/root/autodl-tmp/lcw_functional_branch30_20261203")
HISTORY = Path("/root/autodl-tmp/lcw_v5_report10_20261203/history")


class Panels:
    def __init__(self):
        self.lines, self.genes, self.actions, self.x, self.par, self.mid, self.groups, _ = load(LUNG)
        self.tables = panelmean(self.groups, len(self.lines), len(self.actions))
        values = defaultdict(list)
        for row in list(rows(LUNG / "raw/dtp2.xlsx"))[2:]:
            if len(row) < 9 or str(row[4]).lower() != "sequential":
                continue
            key = (str(row[1]).strip(), row[2])
            if row[0] in self.lines and key in self.actions and all(isinstance(row[j], (int, float)) for j in (7, 8)) and row[7] > 0:
                values[self.lines.index(row[0]), self.actions.index(key)].append(1 - row[8] / row[7])
        self.mono = np.array([[np.median(values[g, a]) if values[g, a] else np.nan for a in range(len(self.actions))] for g in range(len(self.lines))])
        self.d = read(SimpleNamespace(annotation=HISTORY/"GSE289836_barcode_mappings_true_annotated.csv.gz", counts=HISTORY/"iris_condition_counts.npz"))

    def units(self, panel):
        return list(range(len(self.lines))) if panel == "lung" else self.d["branches"]

    def permitted(self, panel, excluded):
        return panel != "lung" or sum(np.isfinite(self.mid[k]).all() for k in self.units(panel) if k not in excluded) >= 2

    def fold(self, panel, excluded):
        if panel == "lung":
            tr = np.array([g for g in self.units(panel) if g not in excluded])
            z, observed, xp, encoder = encode(self.x, self.par, self.mid, tr)
            origin = (xp - encoder["center"]) @ encoder["basis"]
            n = len(self.actions)
            g, ai, aj, dy, weight = pairs(self.groups, tr)
            common = self.tables[tr].mean(0)
            dx = xp - xp[tr].mean(0)
            direct = common + dx @ ridge(dx[tr], self.tables[tr] - common)
            groups = [(g, str(k), g*n+ids, y[:, None]) for k, (g, _, _, ids, y) in enumerate(self.groups) if len(ids) >= 2]
            mono_rows = self.mono[tr]
            mono_mean = np.array([np.mean(v[np.isfinite(v)]) if np.isfinite(v).any() else 0. for v in mono_rows.T])
            # Only fit drug-level means on the training monotherapy assays.
            return SimpleNamespace(panel=panel, tr=tr, z=z, s=origin, obs=observed, encoder=encoder, groups=groups,
                a=np.tile(np.eye(n), (len(z), 1)), g=np.repeat(np.arange(len(z)), n), mono=mono_mean[:, None],
                b=np.tile(common, len(z))[:, None], direct=direct.reshape(-1, 1),
                i=g*n+ai, j=g*n+aj, dy=dy[:, None], w=weight)
        d = self.d
        tr = np.array([g for g in d["linked"] if g not in excluded])
        fold = Fold(d, tr)
        z = fold.z["open"]
        middle = fold.y[[d["mid"][g] for g in tr]]
        center = middle.mean(0)
        basis = np.linalg.svd(middle-center, full_matrices=False)[2][:4].T
        basis = basis / np.maximum(((middle-center)@basis).std(0), .03)
        # Direct comparator receives complete first and last protocols and their product.
        first = d["first"][d["g"]]
        a = fold.action
        full = np.column_stack((first, a, (first[:, :, None]*a[:, None, :]).reshape(len(a), -1)))
        idx = fold.index
        mean = np.average(full[idx], axis=0, weights=fold.weights)
        target = np.average(fold.y[idx], axis=0, weights=fold.weights)
        wt = np.sqrt(fold.weights / fold.weights.mean())[:, None]
        direct = target + (full-mean) @ ridge((full[idx]-mean)*wt, (fold.y[idx]-target)*wt)
        return SimpleNamespace(panel=panel, tr=tr, z=z, s=np.zeros_like(z), obs=fold.z["measured"], a=a, g=d["g"],
            encoder=dict(center=center, basis=basis, genes=fold.genes), train_rows=d["ends"], mono=None, b=fold.base, direct=direct,
            i=fold.i, j=fold.j, dy=fold.dy, w=fold.pw,
            groups=[(g, str(g), d["ends"][g], fold.y[d["ends"][g]]) for g in d["branches"]])


def score(panel, y, prediction):
    if panel == "lung":
        return metrics(y[:, 0], prediction[:, 0])
    i, j = np.triu_indices(len(y), 1)
    error = prediction-y
    return dict(rmse=float(np.sqrt(((error[i]-error[j])**2).mean(1)).mean()), endpoint=float(np.sqrt((error**2).mean())))


def dev_loss(f, g, p):
    scores = [score(f.panel, y, p[ids]) for k, _, ids, y in f.groups if k == g]
    if f.panel == "lung":
        return np.mean([r["regret"] + .2*r["rmse"] for r in scores])
    return np.mean([r["rmse"] for r in scores])
