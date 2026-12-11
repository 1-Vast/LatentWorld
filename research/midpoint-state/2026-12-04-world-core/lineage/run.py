"""Predict D6 G-CSF minus M-CSF RNA from D2 cells with clone-isolated tuning."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.special import softmax


def weighted_centers(x, w, k):
    rng = np.random.default_rng(19)
    best_loss, best = np.inf, None
    for _ in range(3):
        centers = [x[rng.choice(len(x),p=w/w.sum())]]
        for _ in range(1,k):
            distance = w * cdist(x,centers,"sqeuclidean").min(1)
            centers.append(x[rng.choice(len(x),p=distance/distance.sum())])
        centers = np.stack(centers)
        for _ in range(100):
            labels = cdist(x,centers,"sqeuclidean").argmin(1)
            updated = np.stack([np.average(x[labels==j],weights=w[labels==j],axis=0)
                                if np.any(labels==j) else centers[j] for j in range(k)])
            if np.array_equal(updated,centers):
                break
            centers = updated
        loss = w@cdist(x,centers,"sqeuclidean").min(1)
        if loss<best_loss:
            best_loss, best = loss, centers
    return best


def rmse(a, b):
    return np.sqrt(np.mean((a - b) ** 2, axis=-1))


def coordinates(data, train, k):
    cells = data["values"].astype(float)
    group, stage = data["group"], data["stage"]
    in_train = np.isin(group, train)
    # Equalize clone-stage contributions to cluster centers.
    weights = 1 / data["count"][group[in_train], stage[in_train]]
    anchors = weighted_centers(cells[in_train],weights,k)
    labels = cdist(cells,anchors,"sqeuclidean").argmin(1)
    n, d = len(data["ids"]), cells.shape[1]
    p = np.zeros((n, 5, k))
    moments = np.zeros((n, 5, k, d))
    np.add.at(p, (group, stage, labels), 1)
    np.add.at(moments, (group, stage, labels), cells)
    count = data["count"].clip(1)
    p /= count[:, :, None]
    moments /= count[:, :, None, None]
    return p, moments


def fit_transport(p, q, penalty, balanced):
    k = p.shape[1]
    prior = (q.mean(0) + .01) / (1 + .01 * k)
    def objective(params):
        log_row = params[:k*k].reshape(k, k) + np.log(prior)
        route = softmax(log_row, axis=1)
        growth = np.ones(k) if balanced else np.exp(params[k*k:])
        matrix = growth[:, None] * route
        raw = (p @ matrix).clip(1e-15)
        totals = raw.sum(1, keepdims=True)
        loss = -(q * np.log(raw / totals)).sum() / len(p)
        gradient = p.T @ (1 / totals - q / raw) / len(p)
        flow = matrix * gradient
        param_gradient = (flow - route * flow.sum(1, keepdims=True)).ravel()
        if not balanced:
            param_gradient = np.r_[param_gradient, flow.sum(1)]
        return loss + .5 * penalty * (params @ params), param_gradient + penalty * params
    n_params = k*k + (0 if balanced else k)
    fit = minimize(objective, np.zeros(n_params), jac=True, method="L-BFGS-B",
                   bounds=[(-7, 7)] * n_params, options={"maxiter":150, "ftol":1e-11})
    if not fit.success:
        raise RuntimeError(fit.message)
    row = softmax(fit.x[:k*k].reshape(k, k) + np.log(prior), axis=1)
    return row if balanced else np.exp(fit.x[k*k:, None]) * row


class Step:
    def __init__(self, p, m, train, count, start, end, penalty, balanced):
        valid = train[(count[train, start] > 0) & (count[train, end] > 0)]
        x, y = p[valid, start], p[valid, end]
        # Subgroup references use all training clones observed at each time.
        def reference(t):
            mass = p[train, t].sum(0)
            fallback = m[train,t].sum((0,1)) / max(mass.sum(),1)
            return (m[train, t].sum(0) + .1*fallback) / (mass[:, None] + .1)
        self.before, self.after = reference(start), reference(end)
        self.matrix = fit_transport(x, y, penalty, balanced)
        _, memory = self.route(x, m[valid, start])
        observed = m[valid,end] - y[...,None]*self.after
        self.keep = ((memory*observed).sum((0,2)) /
                     ((memory**2).sum((0,2)) + penalty*len(valid))).clip(0, 1)

    def route(self, p, m):
        raw = p @ self.matrix
        total = raw.sum(1, keepdims=True)
        residual = m - p[...,None]*self.before
        return raw / total, np.einsum("ij,nig->njg", self.matrix, residual) / total[...,None]

    def __call__(self, p, m, memory=True):
        q, residual = self.route(p, m)
        return q, q[...,None]*self.after + self.keep[None,:,None]*residual*memory


def ridge(x, y, q, alpha):
    center, target = x.mean(0), y.mean(0)
    z = x-center
    gram = z@z.T
    s = np.trace(gram)/max(len(x),1)
    weights = np.linalg.solve(gram + max(alpha*s,1e-7)*np.eye(len(x)), y-target)
    return target + (q-center)@z.T@weights


def evaluate(p, m, count, train, test, penalty, diagnostics):
    pred = {}
    for arm in range(2):
        middle, end = 1+arm, 3+arm
        p0, m0 = p[test,0], m[test,0]
        fit = lambda s, t, b=False: Step(p,m,train,count,s,t,penalty,b)
        x = np.column_stack((p[:,0],m[:,0].reshape(len(p),-1)))
        flat = lambda v: v.reshape(len(v),-1)
        both = train[(count[train,3:] > 0).all(1)]
        complete = train[count[train,end]>0]
        def out(name, value):
            pred.setdefault(name,[]).append(value)
        out("common",np.broadcast_to(m[both,end].sum(1).mean(0),(len(test),m.shape[-1])))
        out("moment_direct",ridge(x[complete],m[complete,end].sum(1),x[test],penalty))
        origin = m[:,0].sum(1)
        out("full_ridge",ridge(origin[complete],m[complete,end].sum(1),origin[test],penalty))
        # Unconstrained two-step ridge can read the same intermediate labels and moments.
        has_mid = train[count[train,middle]>0]
        paired = has_mid[count[has_mid,end]>0]
        xm = np.column_stack((p[:,middle],flat(m[:,middle])))
        predicted = ridge(x[has_mid],xm[has_mid],x[test],penalty)
        out("moment_roll",ridge(xm[paired],m[paired,end].sum(1),predicted,penalty))
        for balanced in [False,True]:
            first, second = fit(0,middle,balanced), fit(middle,end,balanced)
            pm, mm = first(p0,m0)
            y = second(pm,mm)[1].sum(1)
            out("balanced" if balanced else "open",y)
            if balanced:
                continue
            out("direct_transport",fit(0,end)(p0,m0)[1].sum(1))
            pm_no, mm_no = first(p0,m0,False)
            out("mass_only",second(pm_no,mm_no,False)[1].sum(1))
            # Retain each clone's D2 state and apply the training-average update.
            p_train, m_train = first(p[train,0],m[train,0])
            pk = (p0 + (p_train-p[train,0]).mean(0)).clip(1e-10)
            pk /= pk.sum(1,keepdims=True)
            mk = m0+(m_train-m[train,0]).mean(0)
            out("skip_update",second(pk,mk)[1].sum(1))
            donor = np.roll(np.arange(len(test)),1)
            out("swap_state",second(pm[donor],mm[donor])[1].sum(1))
            ps = (pk+(pm-pk)[donor]).clip(1e-10)
            ps /= ps.sum(1,keepdims=True)
            out("swap_update",second(ps,mk+(mm-mk)[donor])[1].sum(1))
            if diagnostics:
                # With a fixed pair of actions the two fractional maps compose exactly.
                assert np.allclose(first.after,second.before)
                combined = first.matrix@second.matrix
                terminal_mass = p0@combined
                retained = (first.matrix*first.keep)@second.matrix@second.keep
                moment = terminal_mass@second.after + np.einsum("i,nig->ng",retained,m0-p0[...,None]*first.before)
                one_pass = moment/terminal_mass.sum(1,keepdims=True)
                np.testing.assert_allclose(one_pass,y,rtol=1e-11,atol=1e-11)
                out("collapsed",one_pass)
                observed = count[test,middle]>0
                result = np.full_like(y,np.nan)
                result[observed] = second(p[test[observed],middle],m[test[observed],middle])[1].sum(1)
                out("measured",result)
    return {name:np.stack(v,axis=1) for name,v in pred.items()}


def main(src, output):
    output.mkdir(exist_ok=True,parents=True)
    data = dict(np.load(src,allow_pickle=False))
    f, count = data["fold"],data["count"]
    actual = data["target"][:,3:5]
    eligible = (count[:,3:]>0).all(1)
    result, selected = {},[]
    for hold in np.unique(f):
        train, test = np.flatnonzero(f!=hold),np.flatnonzero(f==hold)
        errors = {}
        for inner in np.unique(f[train]):
            fit, val = train[f[train]!=inner],train[f[train]==inner]
            keep = eligible[val]
            truth = actual[val[keep],0]-actual[val[keep],1]
            for k in (2,4):
                p,m = coordinates(data,fit,k)
                for penalty in (.01,.5):
                    runs = evaluate(p,m,count,fit,val,penalty,False)
                    for name,y in runs.items():
                        errors.setdefault((name,k,penalty),[]).extend(rmse(y[keep,0]-y[keep,1],truth))
        choices = {}
        tied = {"measured","mass_only","balanced","skip_update","swap_state","swap_update","collapsed"}
        for name in sorted({key[0] for key in errors}|{"measured","collapsed"}):
            objective = "open" if name in tied else name
            key = min((a for a in errors if a[0]==objective),key=lambda a:np.mean(errors[a]))
            choices[name] = key[1:]
        selected.append(choices)
        for k in (2,4):
            p,m = coordinates(data,train,k)
            for penalty in (.01,.5):
                names = [n for n,choice in choices.items() if choice==(k,penalty)]
                if not names:
                    continue
                runs = evaluate(p,m,count,train,test,penalty,True)
                for n in names:
                    result.setdefault(n,np.full_like(actual,np.nan))[test] = runs[n]
    metrics = {}
    for name,y in result.items():
        ids = np.flatnonzero(eligible & np.isfinite(y).all((1,2)))
        branch = rmse(y[ids,0]-y[ids,1],actual[ids,0]-actual[ids,1])
        endpoint = rmse(y[ids],actual[ids]).mean(1)
        metrics[name] = {"n":len(ids),"branch":float(branch.mean()),"endpoint":float(endpoint.mean()),
                         "branch_fold":[float(branch[f[ids]==i].mean()) for i in np.unique(f)]}
    truth = actual[eligible,0]-actual[eligible,1]
    loss = lambda name: rmse(result[name][eligible,0]-result[name][eligible,1],truth)
    rng = np.random.default_rng(791)
    samples = rng.integers(0,len(truth),(10000,len(truth)))
    gaps = {}
    for name in ("common","full_ridge","moment_direct","moment_roll","balanced","mass_only","skip_update","swap_state","swap_update","direct_transport"):
        gap = loss("open")-loss(name)
        gaps[name] = {"mean":float(gap.mean()),"ci_descriptive":np.quantile(gap[samples].mean(1),[.025,.975]).tolist()}
    np.savez_compressed(output/"predictions.npz",**result,actual=actual,ids=data["ids"],fold=f,count=count)
    report = {"metrics":metrics,"paired":gaps,"selection":selected,
              "collapse_max_delta":float(np.abs(result["open"]-result["collapsed"]).max()),
              "swap_indices":{str(i):np.roll(np.flatnonzero(f==i),1).tolist() for i in np.unique(f)},
              "source_sha256":hashlib.sha256(src.read_bytes()).hexdigest(),
              "evaluated":int(eligible.sum()),"starting_cells":np.unique(count[eligible,0],return_counts=True)[1].tolist()}
    (output/"scores.json").write_text(json.dumps(report,indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
