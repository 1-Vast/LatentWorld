"""Two consecutive pre-recorded inputs to tracked cells. CPU, NumPy only."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OFFSETS = np.array([-1, -5, -11])


def make_fold(panel, rep):
    time, y, light = [panel[f"r{rep}_{k}"] for k in ("time", "y", "light")]
    on = np.flatnonzero(light)
    assert np.all((on - on[0]) % 10 == 0)
    pieces = []
    for t in range(on[0], on[-1], 10):
        three = [y[:, t + shift + OFFSETS] for shift in (0, 10, 20)]
        valid = np.isfinite(np.column_stack(three)).all(1)
        idx = np.flatnonzero(valid)
        info = np.column_stack([np.full(len(idx), k) for k in
                                (rep, time[t], light[t], light[t + 10])] + [idx])
        pieces.append(np.column_stack([info, *[b[idx] for b in three]]))
    rows = np.vstack(pieces)
    # Clock proxy labels come exclusively from the recorded training schedule.
    clock_rows = []
    for t in range(on[0] + 1, on[-1] + 1):
        x = y[:, t + OFFSETS]
        x = x[np.isfinite(x).all(1)]
        elapsed = min(20, t - 1 - on[on < t][-1]) / 20
        clock_rows.append(np.column_stack([x, np.full(len(x), elapsed)]))
    return rows, np.vstack(clock_rows)


def linear(x, y, penalty):
    mean = x.mean(0)
    scale = x.std(0)
    scale[scale < 1e-8] = 1
    z = (x - mean) / scale
    bias = y.mean(0)
    weight = np.linalg.solve(z.T @ z + penalty * np.eye(x.shape[1]), z.T @ (y - bias))
    return lambda a: ((a - mean) / scale) @ weight + bias


def progress(clock):
    fit = linear(clock[:, :3], clock[:, 3], 8)
    return lambda x: np.clip(fit(x), 0, 1)


def features(x, a, flags, phase):
    v, near, far = x.T
    d, slow = v - near, v - far
    pieces = [v, a]
    if 1 in flags:
        pieces.extend([d, slow])
    if 2 in flags:
        pieces.extend([a * v, a * d, a * slow])
    if 3 in flags or 4 in flags:
        q = phase(x)
        pieces.append(q)
        if 4 in flags:
            pieces.append(a * q)
    if 5 in flags:
        pieces.extend([d*d, slow*slow, d*slow])
    if 7 in flags:
        pieces.append(np.tanh(100 * d * slow))
    if 9 in flags:
        pieces.extend([a*d*d, a*d*slow, a*slow*slow])
    return np.column_stack(pieces)


def step_model(rows, phase, flags, extras=()):
    # A slot used as both first and second in overlapping windows gets one training row.
    first, second = rows[:, [0, 1, 4]], rows[:, [0, 1, 4]].copy()
    second[:, 1] += 10
    _, unique = np.unique(np.vstack([first, second]), return_index=True, axis=0)
    x = np.vstack([rows[:, 5:8], rows[:, 8:11]])[unique]
    target = np.vstack([rows[:, 8:10], rows[:, 11:13]])[unique]
    a = np.r_[rows[:, 2], rows[:, 3]][unique]
    if extras:
        x = np.vstack([x, *[s[0] for s in extras]])
        a = np.concatenate([a, *[s[1] for s in extras]])
        target = np.vstack([target, *[s[2] for s in extras]])
    base = x[:, :1] if 6 in flags else 0
    fit = linear(features(x, a, flags, phase), target - base, 32 if 6 in flags else 1)

    def step(state, action):
        out = fit(features(state, action, flags, phase))
        if 6 in flags:
            out += state[:, :1]
        if 10 in flags:
            out = 0.85*out + 0.15*state[:, :1]
        return np.column_stack([out, state[:, 0]])
    return step


def train(folds, keys, flags):
    rows = np.vstack([folds[i][0] for i in keys])
    phase = progress(np.vstack([folds[i][1] for i in keys]))
    extras = []
    if 8 in flags:
        for hold in keys:
            rest = [i for i in keys if i != hold]
            other = np.vstack([folds[i][0] for i in rest])
            clock = progress(np.vstack([folds[i][1] for i in rest]))
            mini = step_model(other, clock, flags)
            q = folds[hold][0]
            extras.append((mini(q[:, 5:8], q[:, 2]), q[:, 3], q[:, 11:13]))
    return step_model(rows, phase, flags, extras), phase


def scores(info, prediction, truth):
    units = {}
    for r in np.unique(info[:, 0]).astype(int):
        sel = info[:, 0] == r
        pairs = {}
        for a,b in np.unique(info[sel, 2:4], axis=0):
            mask = sel & (info[:, 2] == a) & (info[:, 3] == b)
            pairs[f"{int(a)}{int(b)}"] = np.sqrt(np.mean((prediction[mask]-truth[mask])**2, axis=0)).tolist()
        units[str(r)] = pairs
    return {"macro": float(np.mean([np.mean(list(p.values())) for p in units.values()])),
            "by_repeat_pair": units}


def direct_features(x, a, b, phase):
    v, mid, far = x.T
    block = np.column_stack([np.ones(len(x)), x, v-mid, v-far, (v-mid)**2, (v-far)**2,
                             (v-mid)*(v-far), phase(x)])
    return np.column_stack([block, a[:,None]*block, b[:,None]*block, (a*b)[:,None]*block])


def mlp(train_x, y, query):
    """One hidden layer, 32 tanh units, 160 full-batch Adam steps, three fixed seeds."""
    center, scale = train_x.mean(0), train_x.std(0)
    scale[scale < 1e-7] = 1
    x, q = (train_x-center)/scale, (query-center)/scale
    offset, spread = y.mean(0), y.std(0)
    target = (y-offset)/spread
    output = []
    for seed in (7, 17, 29):
        rng = np.random.default_rng(seed)
        w = [rng.normal(0, x.shape[1]**-.5, (x.shape[1],32)), np.zeros(32),
             rng.normal(0, 32**-.5, (32,2)), np.zeros(2)]
        m, s = [np.zeros_like(p) for p in w], [np.zeros_like(p) for p in w]
        for t in range(1,161):
            h = np.tanh(x@w[0]+w[1])
            e = (h@w[2]+w[3]-target)/len(x)
            dh = (e@w[2].T)*(1-h*h)
            g = [x.T@dh+.001*w[0], dh.sum(0), h.T@e+.001*w[2], e.sum(0)]
            for k in range(4):
                m[k] = .9*m[k]+.1*g[k]
                s[k] = .999*s[k]+.001*g[k]*g[k]
                w[k] -= .01*(m[k]/(1-.9**t))/(np.sqrt(s[k]/(1-.999**t))+1e-8)
        output.append((np.tanh(q@w[0]+w[1])@w[2]+w[3])*spread+offset)
    return np.mean(output,axis=0)


def prediction(step, x, a, b):
    mid = step(x, a)
    return mid, step(mid, b)[:, :2]


def main(stage):
    data = HERE/"panel.npz"
    panel_hash = hashlib.sha256(data.read_bytes()).hexdigest()
    dev_file = HERE/"development.json"
    with np.load(data,allow_pickle=False) as panel:
        folds = {i:make_fold(panel,i) for i in range(1, (4 if stage=="develop" else 6))}
    fit = np.vstack([folds[i][0] for i in (1,2)])
    dev = folds[3][0]
    if stage == "develop":
        kept, log = set(), []
        for i in range(11):
            proposed = kept | ({i} if i else set())
            step, _ = train(folds,(1,2),proposed)
            _, p = prediction(step,dev[:,5:8],dev[:,2],dev[:,3])
            value = scores(dev[:,:5],p,dev[:,11:13])["macro"]
            accept = (not i) or value < best
            log.append({"round":i,"parent":sorted(kept),"candidate":sorted(proposed),
                        "score":value,"accept":accept})
            if accept:
                kept, best = proposed,value
        clock = progress(np.vstack([folds[i][1] for i in (1,2)]))
        train_x = direct_features(fit[:,5:8],fit[:,2],fit[:,3],clock)
        val_x = direct_features(dev[:,5:8],dev[:,2],dev[:,3],clock)
        ridge_dev = {str(k):scores(dev[:,:5],linear(train_x,fit[:,11:13],k)(val_x),
                                   dev[:,11:13])["macro"] for k in (1,16,128)}
        record = dict(panel_sha256=panel_hash,rounds=log,kept=sorted(kept),
                      direct_ridge_dev=ridge_dev,penalty=int(min(ridge_dev,key=ridge_dev.get)))
        dev_file.write_text(json.dumps(record,indent=2)+"\n",encoding="utf-8")
        print([(v["round"],round(v["score"],6),v["accept"]) for v in log]);return
    record = json.loads(dev_file.read_text())
    assert record["panel_sha256"] == panel_hash
    flags = set(record["kept"])
    step, phase = train(folds,(1,2,3),flags)
    train_rows = np.vstack([folds[i][0] for i in (1,2,3)])
    test = np.vstack([folds[i][0] for i in (4,5)])
    info,x,a,b = test[:,:5],test[:,5:8],test[:,2],test[:,3]
    true_mid, truth = test[:,8:11],test[:,11:13]
    mid, opened = prediction(step,x,a,b)
    fake = test.copy();fake[:,8:14] = np.nan
    np.testing.assert_array_equal(prediction(step,fake[:,5:8],fake[:,2],fake[:,3])[1],opened)
    perm = np.arange(len(test))
    for group in np.unique(info[:,:2],axis=0):
        k = np.where((info[:,:2] == group).all(1))[0]
        perm[k] = np.roll(k,1)
    dt = direct_features(train_rows[:,5:8],train_rows[:,2],train_rows[:,3],phase)
    dq = direct_features(x,a,b,phase)
    average = {tuple(pair):train_rows[(train_rows[:,2:4]==pair).all(1),11:13].mean(0)
               for pair in np.unique(train_rows[:,2:4],axis=0)}
    pred = dict(open=opened, reset=step(true_mid,b)[:,:2], swapped=step(mid[perm],b)[:,:2],
                reset_swapped=step(true_mid[perm],b)[:,:2],
                flipped_second=step(mid,1-b)[:,:2], carry=np.repeat(x[:,:1],2,axis=1),
                pair_mean=np.array([average[tuple(row)] for row in info[:,2:4]]),
                direct_ridge=linear(dt,train_rows[:,11:13],record["penalty"])(dq),
                direct_mlp=mlp(dt,train_rows[:,11:13],dq))
    base_step,_ = train(folds,(1,2,3),set())
    pred["r0"] = prediction(base_step,x,a,b)[1]
    by = {name:scores(info,p,truth) for name,p in pred.items()}
    clocks = [folds[i][1] for i in (4,5)]
    train_mean = np.vstack([folds[i][1] for i in (1,2,3)])[:,3].mean()
    receipt = dict(scores=by,rows_by_rep={r:len(f[0]) for r,f in folds.items()},
                   first_prediction=scores(info,mid[:,:2],true_mid[:,:2]),
                   phase_mae_minutes=[float(abs(phase(c[:,:3])-c[:,3]).mean()*20) for c in clocks],
                   phase_mean_mae_minutes=[float(abs(train_mean-c[:,3]).mean()*20) for c in clocks],
                   panel_sha256=panel_hash, coordinates=["second+9 minutes","second+5 minutes"])
    np.savez_compressed(HERE/"predictions.npz",info=info,truth=truth,mid=mid,true_mid=true_mid,
                        **pred)
    (HERE/"scores.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf-8")
    print({k:round(v["macro"],6) for k,v in by.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=["develop","score"])
    main(parser.parse_args().stage)
